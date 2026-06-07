import os
from typing import List, Dict

from config import (
    BATCH_SIZE,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    FAISS_INDEX_PATH,
    PDF_FOLDER,
    TOP_K,
)
from logger import get_logger
from pdf_ingestion.chunker import Chunker
from pdf_ingestion.pdf_loader import PDFLoader
from pdf_ingestion.preprocessor import TextPreprocessor
from embeddings.embedding_model import EmbeddingModel
from storage.faiss_storage import FAISSStore
from storage.redis_store import RedisStore
from retrieval.bm25_retriever import BM25Retriever
from retrieval.dense_retriever import DenseRetriever
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.query_processor import QueryProcessor
from context.context_builder import ContextBuilder
from prompt.prompt_template import PromptTemplate

logger = get_logger(__name__)


class RAGPipeline:
    def __init__(self):
        self.loader = PDFLoader()
        self.preprocessor = TextPreprocessor(lowercase=True)
        self.chunker = Chunker(chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        self.embedder = EmbeddingModel()
        self.redis_store = RedisStore()
        self.context_builder = ContextBuilder()
        self.prompt_template = PromptTemplate()
        self.query_processor = QueryProcessor(self.embedder)
        self.faiss_store = None
        self.hybrid = None

    def build_index(self) -> int:
        self.redis_store.clear()
        chunk_texts: List[str] = []
        total_chunks = 0

        if not os.path.isdir(PDF_FOLDER):
            raise FileNotFoundError(f"PDF folder does not exist: {PDF_FOLDER}")

        for filename in sorted(os.listdir(PDF_FOLDER)):
            if not filename.lower().endswith(".pdf"):
                continue

            pdf_path = os.path.join(PDF_FOLDER, filename)
            pages = self.loader.extract(pdf_path)
            logger.info("Extracted %d pages from %s", len(pages), filename)

            for page in pages:
                cleaned = self.preprocessor.clean(page["text"])
                chunks = self.chunker.chunk(cleaned)
                for position, chunk_text in enumerate(chunks):
                    metadata = {
                        "chunk_id": total_chunks,
                        "source": page["source"],
                        "page": page["page_number"],
                        "position": position,
                        "text": chunk_text,
                    }
                    self.redis_store.save_chunk(str(total_chunks), metadata)
                    chunk_texts.append(chunk_text)
                    total_chunks += 1

        if total_chunks == 0:
            raise RuntimeError("No document chunks were indexed. Check the PDF folder and extraction pipeline.")

        logger.info("Generating embeddings for %d chunks", total_chunks)
        embeddings = []
        for start in range(0, len(chunk_texts), BATCH_SIZE):
            slice_texts = chunk_texts[start : start + BATCH_SIZE]
            embeddings.append(self.embedder.encode(slice_texts))

        matrix = self._stack_embeddings(embeddings)
        self.faiss_store = FAISSStore(dimension=matrix.shape[1])
        self.faiss_store.add(matrix.astype("float32"))
        self.faiss_store.save(FAISS_INDEX_PATH)

        logger.info("Index built and persisted to %s", FAISS_INDEX_PATH)
        return total_chunks

    def _stack_embeddings(self, batches: List) -> "np.ndarray":
        import numpy as np

        return np.vstack(batches)

    def load_index(self) -> None:
        if self.faiss_store is None:
            self.faiss_store = FAISSStore.from_path(FAISS_INDEX_PATH)

        chunk_data = self.redis_store.get_all_chunks()
        if not chunk_data:
            raise RuntimeError("No chunks found in Redis. Build the index first.")

        chunk_texts = [chunk["text"] for chunk in chunk_data]
        bm25 = BM25Retriever(chunk_texts)
        dense = DenseRetriever(self.embedder, self.faiss_store)
        self.hybrid = HybridRetriever(bm25, dense)
        logger.info("Retrieved %d chunks from Redis and loaded retrieval models", len(chunk_texts))

    def query(self, user_query: str, top_k: int = TOP_K) -> Dict:
        if self.hybrid is None:
            self.load_index()

        cleaned_query, _ = self.query_processor.process(user_query)
        results = self.hybrid.retrieve(cleaned_query, top_k=top_k)
        retrieved_chunks = []
        for chunk_id, score in results:
            metadata = self.redis_store.get_chunk(str(chunk_id))
            if not metadata:
                continue
            metadata["chunk_id"] = chunk_id
            metadata["score"] = score
            retrieved_chunks.append(metadata)

        if not retrieved_chunks:
            return {
                "query": user_query,
                "answer": "No relevant document chunks were found.",
                "sources": [],
                "retrieved_chunks": [],
            }

        context_payload = self.context_builder.build_context(retrieved_chunks)
        prompt = self.prompt_template.build_prompt(user_query, context_payload["context"])

        return {
            "query": user_query,
            "answer": None,
            "context": context_payload["context"],
            "sources": context_payload["sources"],
            "retrieved_chunks": retrieved_chunks,
            "prompt": prompt,
        }

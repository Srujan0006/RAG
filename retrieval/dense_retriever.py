from typing import List, Tuple

from embeddings.embedding_model import EmbeddingModel
from storage.faiss_storage import FAISSStore


class DenseRetriever:
    def __init__(self, embedder: EmbeddingModel, faiss_store: FAISSStore):
        self.embedder = embedder
        self.faiss = faiss_store

    def retrieve(self, query: str, k: int = 10) -> List[Tuple[int, float]]:
        q_emb = self.embedder.encode([query])
        scores, ids = self.faiss.search(q_emb, k)

        results = []
        for score, idx in zip(scores[0].tolist(), ids[0].tolist()):
            if idx < 0:
                continue
            results.append((int(idx), float(score)))
        return results

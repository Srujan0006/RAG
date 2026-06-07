from pdf_ingestion.preprocessor import TextPreprocessor
from embeddings.embedding_model import EmbeddingModel


class QueryProcessor:
    def __init__(self, embedder: EmbeddingModel):
        self.preprocessor = TextPreprocessor(lowercase=True)
        self.embedder = embedder

    def process(self, query: str):
        cleaned = self.preprocessor.clean(query)
        embedding = self.embedder.encode([cleaned])[0]
        return cleaned, embedding

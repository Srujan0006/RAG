from typing import List, Tuple

from rank_bm25 import BM25Okapi


class BM25Retriever:
    def __init__(self, chunks: List[str]):
        tokenized = [chunk.split() for chunk in chunks]
        self.bm25 = BM25Okapi(tokenized)
        self.chunks = chunks

    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        scores = self.bm25.get_scores(query.split())
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
        return [(int(idx), float(score)) for idx, score in ranked[:top_k]]

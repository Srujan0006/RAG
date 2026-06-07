from typing import List, Tuple

from .rrf import ReciprocalRankFusion


class HybridRetriever:
    def __init__(self, bm25, dense):
        self.bm25 = bm25
        self.dense = dense

    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        bm25_results = self.bm25.retrieve(query, top_k=top_k)
        dense_results = self.dense.retrieve(query, k=top_k)
        fused = ReciprocalRankFusion.fuse([bm25_results, dense_results], k=60)
        return fused[:top_k]

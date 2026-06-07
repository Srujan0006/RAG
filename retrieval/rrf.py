from collections import defaultdict
from typing import List, Tuple, Union


class ReciprocalRankFusion:
    @staticmethod
    def fuse(rank_lists: List[Union[List[Tuple[int, float]], List[int]]], k: int = 60) -> List[Tuple[int, float]]:
        scores = defaultdict(float)

        for ranking in rank_lists:
            for position, item in enumerate(ranking):
                doc_id = item[0] if isinstance(item, tuple) else item
                scores[int(doc_id)] += 1.0 / (k + position + 1)

        ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
        return ranked

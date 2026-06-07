import os
import faiss
import numpy as np


class FAISSStore:
    def __init__(self, dimension: int = None, index: faiss.IndexFlatIP = None):
        if index is not None:
            self.index = index
        elif dimension is not None:
            self.index = faiss.IndexFlatIP(dimension)
        else:
            raise ValueError('Either dimension or index must be provided for FAISSStore.')

    @classmethod
    def from_path(cls, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f'FAISS index file not found: {path}')
        index = faiss.read_index(path)
        return cls(index=index)

    def add(self, embeddings: np.ndarray):
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)

    def search(self, query_vector: np.ndarray, k: int = 10):
        faiss.normalize_L2(query_vector)
        scores, ids = self.index.search(query_vector, k)
        return scores, ids

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        faiss.write_index(self.index, path)

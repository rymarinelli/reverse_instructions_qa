"""A thin FAISS wrapper for exact cosine-similarity retrieval.

Vectors coming out of `Embedder.embed` are already L2-normalized, so an
inner-product flat index is equivalent to brute-force cosine similarity.
"""

from __future__ import annotations

import numpy as np


class FaissIndex:
    def __init__(self, vectors: np.ndarray, ids: list[int]):
        import faiss

        if vectors.shape[0] != len(ids):
            raise ValueError("vectors and ids must have the same length")

        self.ids = list(ids)
        self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)

    def search(self, query_vectors: np.ndarray, top_k: int) -> list[list[int]]:
        """Return, per query, the top-k corpus ids ranked by similarity."""
        top_k = min(top_k, len(self.ids))
        _, positions = self._index.search(query_vectors, top_k)
        return [[self.ids[p] for p in row if p != -1] for row in positions]

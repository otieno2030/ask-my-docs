"""
STEP 3 - HYBRID SEARCH with Reciprocal Rank Fusion (RRF).
Combines BM25 (keywords) and vector (meaning) results using RANK POSITIONS only.
"""
from __future__ import annotations

from app.bm25 import BM25
from app.vector import VectorIndex

RRF_K = 60  # standard value from the original RRF paper (Cormack et al., 2009)


def rrf(result_lists: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Fuse several ranked lists of chunk indexes into one.

    Each chunk earns 1 / (k + rank) from every list it appears in.
    Rank 1 -> 1/61, rank 2 -> 1/62, ...  Appearing in BOTH lists adds up.
    """
    scores: dict[int, float] = {}
    for results in result_lists:
        for rank, chunk_index in enumerate(results, start=1):
            scores[chunk_index] = scores.get(chunk_index, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class HybridRetriever:
    def __init__(self, texts: list[str]):
        self.bm25 = BM25(texts)
        self.vector = VectorIndex(texts)

    def search(self, query: str, top_k: int = 5, depth: int = 10):
        """Get `depth` candidates from each retriever, fuse them, keep the best top_k.

        Returns [(chunk_index, rrf_score, bm25_rank, vector_rank), ...]
        The two ranks are kept so we can SEE why a chunk was chosen (None = not found).
        """
        bm25_ids = [i for i, _ in self.bm25.search(query, top_k=depth)]
        vector_ids = [i for i, _ in self.vector.search(query, top_k=depth)]

        fused = rrf([bm25_ids, vector_ids])[:top_k]

        def rank_in(ids: list[int], i: int):
            return ids.index(i) + 1 if i in ids else None

        return [(i, s, rank_in(bm25_ids, i), rank_in(vector_ids, i)) for i, s in fused]
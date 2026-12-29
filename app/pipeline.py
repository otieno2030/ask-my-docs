"""
STEP 4 - THE FULL RETRIEVAL PIPELINE:
    Stage 1: hybrid search (BM25 + Vector + RRF) -> wide shortlist   (recall)
    Stage 2: cross-encoder reranking             -> best few, in order (precision)
"""
from __future__ import annotations

from app.hybrid import HybridRetriever
from app.ingest import Chunk
from app.rerank import Reranker


class Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.hybrid = HybridRetriever([c.text for c in chunks])

        self.reranker = Reranker()

    def search(self, query: str, top_k: int = 3, candidates: int = 10):
        """Returns [(chunk_index, rerank_score, hybrid_position), ...], best first.
        hybrid_position shows where the chunk was BEFORE reranking."""
        # Stage 1: cast a wide net.
        shortlist = self.hybrid.search(query, top_k=candidates)
        hybrid_position = {i: pos for pos, (i, *_) in enumerate(shortlist, start=1)}

        # Stage 2: read each candidate carefully and re-sort.
        reranked = self.reranker.rerank(
            query, [(i, self.chunks[i].text) for i, *_ in shortlist]
        )
        return [(i, score, hybrid_position[i]) for i, score in reranked[:top_k]]
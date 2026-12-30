"""
STEP 4 - THE FULL RETRIEVAL PIPELINE:
    Stage 1: hybrid search (BM25 + Vector + RRF) -> wide shortlist   (recall)
    Stage 2: cross-encoder reranking             -> best few, in order (precision)
    Stage 3: relevance gap filter                -> drop chunks far behind the best one
"""
from __future__ import annotations

from app.hybrid import HybridRetriever
from app.ingest import Chunk
from app.rerank import Reranker

# Rerank scores can't be compared ACROSS questions, but they can WITHIN one question.
# Keep only chunks scoring within MAX_GAP of the best chunk for this question.
# Chosen from measured scores (baby question: best -2.84, others -10.8). Verify in Step 6.
MAX_GAP = 5.0



class Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.hybrid = HybridRetriever([c.text for c in chunks])
        self.reranker = Reranker()

    def search(self, query: str, top_k: int = 3, candidates: int = 10,
               max_gap: float = MAX_GAP):
        """Returns [(chunk_index, rerank_score, hybrid_position), ...], best first.
        hybrid_position shows where the chunk was BEFORE reranking."""
        # Stage 1: cast a wide net.
        shortlist = self.hybrid.search(query, top_k=candidates)
        hybrid_position = {i: pos for pos, (i, *_) in enumerate(shortlist, start=1)}


        # Stage 2: read each candidate carefully and re-sort.
        reranked = self.reranker.rerank(
            query, [(i, self.chunks[i].text) for i, *_ in shortlist]
        )
        if not reranked:
            return []

        # Stage 3: drop chunks that are far less relevant than the best one,
        # so the LLM isn't tempted to blend unrelated paragraphs into its answer.
        best = reranked[0][1]
        kept = [(i, s) for i, s in reranked[:top_k] if s >= best - max_gap]
        return [(i, s, hybrid_position[i]) for i, s in kept]
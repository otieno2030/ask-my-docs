"""
STEP 4 - RERANKING with a cross-encoder.
Reads the question TOGETHER with each candidate paragraph and scores how well it answers it.
"""
from __future__ import annotations

from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    def __init__(self, model_name: str = MODEL_NAME):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[tuple[int, str]]) -> list[tuple[int, float]]:
        """candidates = [(chunk_index, text), ...]
        Returns [(chunk_index, relevance_score), ...], most relevant first."""
        if not candidates:
            return []

        # One (question, paragraph) pair per candidate - the model reads each pair together.
        pairs = [(query, text) for _, text in candidates]
        scores = self.model.predict(pairs)

        ranked = sorted(
            zip([i for i, _ in candidates], scores),
            key=lambda item: item[1],
            reverse=True,
        )
        return [(int(i), float(s)) for i, s in ranked]
"""
STEP 2 - VECTOR SEARCH: find chunks by MEANING, not exact words.
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class VectorIndex:
    def __init__(self, texts: list[str], model_name: str = MODEL_NAME):
        self.model = SentenceTransformer(model_name)
        # Encode every chunk ONCE. Shape: (number_of_chunks, 384)
        self.vectors = self.model.encode(texts, normalize_embeddings=True)


    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        """Return the closest chunks as [(chunk_index, similarity), ...], best first."""
        q = self.model.encode(query, normalize_embeddings=True)
        # One dot product per chunk = cosine similarity with every chunk at once.
        scores = self.vectors @ q
        best = np.argsort(-scores)[:top_k]          # indices sorted high -> low
        return [(int(i), float(scores[i])) for i in best]
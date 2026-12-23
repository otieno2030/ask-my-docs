"""
STEP 1B - BM25 KEYWORD SEARCH, written from scratch.
Scores each chunk by how well its words match the question's words.
"""
from __future__ import annotations

import math
import re
from collections import Counter

# Words so common they tell us nothing about the topic.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "be", "to", "of", "and", "or", "in",
    "on", "for", "with", "at", "by", "it", "this", "that", "do", "does", "i",
    "my", "can", "how", "what", "when", "much", "many", "if", "as", "from",
}


def tokenize(text: str) -> list[str]:
    """'How many SICK days?' -> ['sick', 'days']"""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1   # how fast repeats stop helping
        self.b = b     # how much short paragraphs are boosted

        # For each chunk: count how many times each word appears.
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)

        # df = in how many chunks does each word appear?
        n = len(self.docs)
        df = Counter(word for d in self.docs for word in d)

        # IDF: rare words get big scores, common words small ones.
        self.idf = {
            word: math.log(1 + (n - f + 0.5) / (f + 0.5))
            for word, f in df.items()
        }

    def score(self, query: str, i: int) -> float:
        """How well does chunk number i match the query?"""
        doc = self.docs[i]
        length = self.lengths[i]
        total = 0.0
        for word in tokenize(query):
            tf = doc.get(word, 0)          # times this word appears in the chunk
            if tf == 0:
                continue                    # Rule 1: no match, no points
            length_ratio = length / self.avg_len
            dampen = tf + self.k1 * (1 - self.b + self.b * length_ratio)
            # Rule 2 (idf) x Rule 3 (diminishing repeats + length boost)
            total += self.idf[word] * tf * (self.k1 + 1) / dampen
        return total

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        """Return the best chunks as [(chunk_index, score), ...], best first."""
        scored = [(i, self.score(query, i)) for i in range(len(self.docs))]
        scored = [s for s in scored if s[1] > 0]          # drop zero matches
        scored.sort(key=lambda s: s[1], reverse=True)
        return scored[:top_k]
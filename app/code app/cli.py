"""Hybrid search from the terminal:
    python -m app.cli "time off after having a baby"
"""
import sys

from app.hybrid import HybridRetriever
from app.ingest import load_corpus


def fmt_rank(rank):
    return f"#{rank}" if rank else "--"


def main() -> None:
    query = " ".join(sys.argv[1:]) or "How many sick days do I get?"
    chunks = load_corpus("docs")
    retriever = HybridRetriever([c.text for c in chunks])

    print(f"\nQuestion: {query}\n")
    print("--- Hybrid (BM25 + Vector, fused with RRF) ---")
    for pos, (i, score, bm25_rank, vec_rank) in enumerate(retriever.search(query), start=1):
        c = chunks[i]
        print(f"{pos}. [{c.chunk_id}]  rrf={score:.4f}   "
              f"(BM25 {fmt_rank(bm25_rank)}, Vector {fmt_rank(vec_rank)})")
        print(f"   {c.text[:90]}...")
    print()


if __name__ == "__main__":
    main()
"""Developer tool: compare all three retrievers side by side.
    python -m app.compare "time off after having a baby"
"""
import sys

from app.hybrid import HybridRetriever
from app.ingest import load_corpus


def show(title, rows, chunks):
    print(f"--- {title} ---")
    if not rows:
        print("   (no matches)")
    for pos, (i, score) in enumerate(rows, start=1):
        print(f"{pos}. [{chunks[i].chunk_id}]  score={score:.4f}")
    print()



def main() -> None:
    query = " ".join(sys.argv[1:]) or "How many sick days do I get?"
    chunks = load_corpus("docs")
    hybrid = HybridRetriever([c.text for c in chunks])   # contains both BM25 and Vector

    print(f"\nQuestion: {query}\n")
    show("BM25 (keywords)", hybrid.bm25.search(query, top_k=3), chunks)
    show("Vector (meaning)", hybrid.vector.search(query, top_k=3), chunks)
    show("Hybrid (RRF fusion)",
         [(i, s) for i, s, *_ in hybrid.search(query, top_k=3)], chunks)


if __name__ == "__main__":
    main()
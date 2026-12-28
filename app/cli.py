"""Compare keyword vs meaning search:
    python -m app.cli "time off after having a baby"
"""
import sys

from app.bm25 import BM25
from app.ingest import load_corpus
from app.vector import VectorIndex


def show(title, results, chunks):
    print(f"--- {title} ---")
    if not results:
        print("   (no matches)\n")
    for rank, (i, score) in enumerate(results, start=1):
        c = chunks[i]

        print(f"{rank}. [{c.chunk_id}]  score={score:.2f}")
        print(f"   {c.text[:90]}...")
    print()


def main() -> None:
    query = " ".join(sys.argv[1:]) or "How many sick days do I get?"
    chunks = load_corpus("docs")
    texts = [c.text for c in chunks]

    bm25 = BM25(texts)
    vectors = VectorIndex(texts)

    print(f"\nQuestion: {query}\n")
    show("BM25 (keywords)", bm25.search(query, top_k=3), chunks)
    show("Vector (meaning)", vectors.search(query, top_k=3), chunks)



if __name__ == "__main__":
    main()
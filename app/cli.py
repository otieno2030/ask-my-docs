"""Ask a question from the terminal:
    python -m app.cli "How many sick days do I get?"
"""
import sys

from app.bm25 import BM25
from app.ingest import load_corpus


def main() -> None:
    query = " ".join(sys.argv[1:]) or "How many sick days do I get?"

    chunks = load_corpus("docs")
    index = BM25([c.text for c in chunks])

    print(f"\nQuestion: {query}")

    print(f"Searched {len(chunks)} paragraphs\n")

    for rank, (i, score) in enumerate(index.search(query, top_k=3), start=1):
        c = chunks[i]
        print(f"{rank}. [{c.chunk_id}]  score={score:.2f}")
        print(f"   {c.text}\n")


if __name__ == "__main__":
    main()
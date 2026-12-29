"""Ask a question using the full retrieval pipeline (hybrid + reranking):
    python -m app.cli "time off after having a baby"
"""
import sys

from app.ingest import load_corpus
from app.pipeline import Retriever


def movement(new_pos: int, old_pos: int) -> str:
    if old_pos > new_pos:
        return f"up from #{old_pos}"
    if old_pos < new_pos:
        return f"down from #{old_pos}"
    return "unchanged"



def main() -> None:
    query = " ".join(sys.argv[1:]) or "How many sick days do I get?"
    chunks = load_corpus("docs")
    retriever = Retriever(chunks)

    print(f"\nQuestion: {query}\n")
    print("--- Top results (hybrid search -> cross-encoder rerank) ---")
    for pos, (i, score, hybrid_pos) in enumerate(retriever.search(query), start=1):
        c = chunks[i]
        print(f"{pos}. [{c.chunk_id}]  rerank={score:.2f}   "
              f"({movement(pos, hybrid_pos)} in hybrid)")
        print(f"   {c.text[:90]}...")
    print()



if __name__ == "__main__":
    main()
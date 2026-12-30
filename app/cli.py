"""Ask My Docs - answers HR questions from the documents, with enforced citations:
    python -m app.cli "How many sick days do I get?"
"""
import sys

from app.answer import answer_question
from app.ingest import load_corpus
from app.llm import OllamaLLM
from app.pipeline import Retriever


def main() -> None:
    query = " ".join(sys.argv[1:]) or "How many sick days do I get?"
    chunks = load_corpus("docs")
    retriever = Retriever(chunks)

    # Steps 1-4: find the 3 best paragraphs.
    results = retriever.search(query, top_k=3)
    top_chunks = [chunks[i] for i, *_ in results]

    # Step 5: write an answer from them, with citations checked by code.
    answer = answer_question(query, top_chunks, OllamaLLM())

    print(f"\nQuestion: {query}\n")
    print(f"Answer: {answer.text}\n")

    if answer.cited_ids:
        print("Sources:")
        by_id = {c.chunk_id: c for c in top_chunks}
        for cid in answer.cited_ids:
            print(f"  [{cid}] {by_id[cid].text}")
        print()

    # Debug info for you, the developer:
    print(f"(attempts: {answer.attempts} | retrieved: {', '.join(c.chunk_id for c in top_chunks)})")
    if answer.problems:
        print("Refused because the model's last answer failed these checks:")
        for p in answer.problems:
            print(f"  - {p}")


if __name__ == "__main__":
    main()
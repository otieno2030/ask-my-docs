"""Step 4 tests: after reranking, the right paragraph must be #1 (precision@1)."""
import pytest

from app.ingest import load_corpus
from app.pipeline import Retriever
from app.rerank import Reranker

CHUNKS = load_corpus("docs")


@pytest.fixture(scope="module")
def retriever():
    return Retriever(CHUNKS)


def test_reranker_handles_no_candidates():

    # Edge case: if search finds nothing, reranking returns nothing (no crash).
    assert Reranker().rerank("anything", []) == []


GOLDEN_SET = [
    ("time off after having a baby",             "leave_policy.md#p5"),  # was #4 in hybrid
    ("Am I allowed to do my job from my house?", "remote_work.md#p1"),
    ("KSh 20,000",                               "expenses_policy.md#p4"),
    ("How many sick days do I get?",             "leave_policy.md#p3"),
]


@pytest.mark.parametrize("question, expected_id", GOLDEN_SET)
def test_right_paragraph_ranks_first_after_rerank(retriever, question, expected_id):
    results = retriever.search(question, top_k=3)
    top_ids = [CHUNKS[i].chunk_id for i, *_ in results]

    assert top_ids[0] == expected_id, f"Got {top_ids}"
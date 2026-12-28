"""Vector search tests. We check 'hit@3': is the right paragraph in the TOP 3?
(hit@k is a standard retrieval metric - we'll use it in the CI exam.)"""
import pytest

from app.ingest import load_corpus
from app.vector import VectorIndex

CHUNKS = load_corpus("docs")


@pytest.fixture(scope="module")
def index():
    # scope="module": load the AI model ONCE for all tests in this file.
    return VectorIndex([c.text for c in CHUNKS])



GOLDEN_SET = [
    # The two questions BM25 failed - meaning, not keywords:
    ("time off after having a baby",             "leave_policy.md#p5"),
    ("Am I allowed to do my job from my house?", "remote_work.md#p1"),
    # Ordinary questions should still work:
    ("How many sick days do I get?",             "leave_policy.md#p3"),
    ("What are the core hours?",                 "remote_work.md#p2"),
]


@pytest.mark.parametrize("question, expected_id", GOLDEN_SET)
def test_right_paragraph_in_top_3(index, question, expected_id):
    top_ids = [CHUNKS[i].chunk_id for i, _ in index.search(question, top_k=3)]
    assert expected_id in top_ids, f"Got {top_ids}"
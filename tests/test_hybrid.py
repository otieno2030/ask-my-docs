"""Step 3 tests: a UNIT test of the RRF maths, plus EVALUATION tests of hybrid search."""
import pytest

from app.hybrid import HybridRetriever, rrf
from app.ingest import load_corpus


# ---------- Unit tests: pure maths, no AI model needed ----------

def test_rrf_rewards_agreement():
    # Your real example: BM25 and Vector both put chunk 1 in 2nd place.
    bm25 = [3, 1, 2]
    vector = [5, 1, 4]
    fused = rrf([bm25, vector])
    assert fused[0][0] == 1                                 # agreement wins
    assert fused[0][1] == pytest.approx(2 / 62)             # 1/62 + 1/62


def test_rrf_handles_a_chunk_in_only_one_list():
    fused = dict(rrf([[7], []]))
    assert fused[7] == pytest.approx(1 / 61)


# ---------- Evaluation tests: is the right paragraph in the top 5? ----------

CHUNKS = load_corpus("docs")


@pytest.fixture(scope="module")
def retriever():
    return HybridRetriever([c.text for c in CHUNKS])


GOLDEN_SET = [
    ("time off after having a baby",             "leave_policy.md#p5"),     # vector's strength
    ("Am I allowed to do my job from my house?", "remote_work.md#p1"),      # vector's strength
    ("KSh 20,000",                               "expenses_policy.md#p4"),  # BM25's strength
    ("How many sick days do I get?",             "leave_policy.md#p3"),     # both should agree
]


@pytest.mark.parametrize("question, expected_id", GOLDEN_SET)
def test_hybrid_recall_at_5(retriever, question, expected_id):
    top_ids = [CHUNKS[i].chunk_id for i, *_ in retriever.search(question, top_k=5)]
    assert expected_id in top_ids, f"Got {top_ids}"
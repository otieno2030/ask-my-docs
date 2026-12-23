"""Retrieval tests: for each question, the RIGHT paragraph must rank #1.
This is the first version of our golden set (the CI exam)."""
import pytest

from app.bm25 import BM25, tokenize
from app.ingest import load_corpus

CHUNKS = load_corpus("docs")
INDEX = BM25([c.text for c in CHUNKS])


def test_corpus_loads_all_paragraphs():
    assert len(CHUNKS) == 15


def test_citation_ids_are_unique():

    ids = [c.chunk_id for c in CHUNKS]
    assert len(ids) == len(set(ids))


def test_tokenize_removes_stopwords_and_case():
    assert tokenize("How many SICK days?") == ["sick", "days"]


GOLDEN_SET = [
    ("How many sick days do I get?",                   "leave_policy.md#p3"),
    ("Can I claim alcohol when entertaining clients?", "expenses_policy.md#p3"),
    ("What are the core hours?",                       "remote_work.md#p2"),
    ("How long is paternity leave?",                   "leave_policy.md#p5"),
]



@pytest.mark.parametrize("question, expected_id", GOLDEN_SET)
def test_right_paragraph_ranks_first(question, expected_id):
    top_index, _score = INDEX.search(question, top_k=1)[0]
    assert CHUNKS[top_index].chunk_id == expected_id
"""Step 5B unit tests for citation checking. No AI model needed - pure Python, instant."""
from app.citations import REFUSAL, check_answer, extract_citations, is_refusal

ALLOWED = ["leave_policy.md#p3", "leave_policy.md#p5"]


def test_extracts_citation_ids():
    text = "You get 14 days [leave_policy.md#p3]. Maternity is 3 months [leave_policy.md#p5]."
    assert extract_citations(text) == ["leave_policy.md#p3", "leave_policy.md#p5"]


def test_good_answer_has_no_problems():
    text = "You get 14 days of paid sick leave per year [leave_policy.md#p3]."
    assert check_answer(text, ALLOWED) == []



def test_citation_after_the_full_stop_is_accepted():
    text = "You get 14 days of paid sick leave. [leave_policy.md#p3]"
    assert check_answer(text, ALLOWED) == []


def test_answer_without_citations_is_rejected():
    problems = check_answer("You get 14 days of sick leave.", ALLOWED)
    assert any("no citations" in p for p in problems)


def test_made_up_source_is_rejected():
    problems = check_answer("You get 30 days [benefits.md#p1].", ALLOWED)
    assert any("benefits.md#p1" in p for p in problems)


def test_uncited_sentence_is_rejected():

    text = "You get 14 days [leave_policy.md#p3]. You should also rest well."
    problems = check_answer(text, ALLOWED)
    assert any("You should also rest well." in p for p in problems)


def test_refusal_is_always_allowed():
    assert is_refusal(REFUSAL)
    assert check_answer(REFUSAL, ALLOWED) == []
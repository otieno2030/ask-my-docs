"""Step 5B tests for the answer logic, using a FAKE LLM.
A fake LLM returns answers we script in advance, so we can test the retry and
refusal logic exactly, instantly, and without Ollama running."""
from app.answer import answer_question
from app.citations import REFUSAL
from app.ingest import Chunk

SICK = Chunk("leave_policy.md#p3", "leave_policy.md", "Leave Policy", 3,
             "Employees are entitled to 14 days of paid sick leave per year.")


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0


    def generate(self, system, user):
        self.calls += 1
        return self.replies.pop(0)


def test_valid_answer_is_accepted_first_time():
    llm = FakeLLM(["You get 14 days of paid sick leave [leave_policy.md#p3]."])
    result = answer_question("Sick days?", [SICK], llm)
    assert result.cited_ids == ["leave_policy.md#p3"]
    assert result.attempts == 1 and not result.refused


def test_bad_citation_triggers_a_retry():
    llm = FakeLLM([
        "You get 30 days [benefits.md#p9].",                          # invented source
        "You get 14 days of paid sick leave [leave_policy.md#p3].",   # fixed after feedback

    ])
    result = answer_question("Sick days?", [SICK], llm)
    assert result.attempts == 2
    assert "14 days" in result.text


def test_fails_closed_when_model_never_cites_properly():
    llm = FakeLLM(["You get 30 days.", "Still 30 days, trust me."])
    result = answer_question("Sick days?", [SICK], llm)
    assert result.refused and result.text == REFUSAL
    assert result.problems  # we keep the reasons, for debugging


def test_no_sources_means_refusal_without_calling_the_model():
    llm = FakeLLM([])
    result = answer_question("Sick days?", [], llm)

    assert result.refused and llm.calls == 0
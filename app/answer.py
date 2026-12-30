"""
STEP 5B - GENERATION: write an answer from the retrieved paragraphs, with enforced citations.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from app.citations import REFUSAL, check_answer, extract_citations, is_refusal
from app.ingest import Chunk

SYSTEM_PROMPT = f"""You are an HR assistant. You answer employee questions using ONLY the sources provided.

Rules:
1. Use only facts written in the sources. Never use outside knowledge.
2. After EVERY sentence, add the ID of the source it came from in square brackets,
   copied exactly as shown, for example [handbook.md#p2].

3. If the sources answer only part of the question, answer that part.
4. Only if the sources contain NOTHING relevant to the question, reply with exactly
   this sentence and nothing else:
   {REFUSAL}
5. Keep the answer short: 1 to 3 sentences. Do not add advice that is not in the sources.

Example:
Sources:
[handbook.md#p2] Staff get a free lunch on Fridays.
Question: Do we get free food?
Answer: Staff get a free lunch on Fridays [handbook.md#p2]."""


@dataclass
class Answer:
    text: str

    cited_ids: list[str] = field(default_factory=list)
    refused: bool = False
    attempts: int = 0
    problems: list[str] = field(default_factory=list)  # problems from the LAST failed attempt


def build_user_prompt(question: str, chunks: list[Chunk]) -> str:
    sources = "\n".join(f"[{c.chunk_id}] {c.text}" for c in chunks)
    return f"Sources:\n{sources}\n\nQuestion: {question}\nAnswer:"


def answer_question(question: str, chunks: list[Chunk], llm, max_attempts: int = 2) -> Answer:
    """Ask the LLM, check its citations, retry once with feedback, and refuse if it still fails."""
    if not chunks:
        return Answer(text=REFUSAL, refused=True)   # nothing retrieved: don't even ask the model


    allowed_ids = [c.chunk_id for c in chunks]
    prompt = build_user_prompt(question, chunks)
    problems: list[str] = []

    for attempt in range(1, max_attempts + 1):
        text = llm.generate(SYSTEM_PROMPT, prompt)
        problems = check_answer(text, allowed_ids)

        if not problems:
            return Answer(
                text=text,
                cited_ids=sorted(set(extract_citations(text))),
                refused=is_refusal(text),
                attempts=attempt,
            )


        # Tell the model exactly what was wrong and ask again.
        feedback = "\n".join(f"- {p}" for p in problems)
        prompt = (
            f"{build_user_prompt(question, chunks)}\n\n"
            f"Your previous answer was rejected:\n{text}\n\n"
            f"Problems:\n{feedback}\n\n"
            f"Write the answer again and follow every rule."
        )

    # Still failing after every attempt: FAIL CLOSED. Never show an unverified answer.
    return Answer(text=REFUSAL, refused=True, attempts=max_attempts, problems=problems)
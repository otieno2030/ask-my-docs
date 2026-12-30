"""
STEP 5B - CITATION ENFORCEMENT.
We never trust the model's answer. Code checks every citation before a user sees it.
"""
from __future__ import annotations

import re

REFUSAL = "I can't find this in the documents."

# Matches citations like [leave_policy.md#p3]
CITATION = re.compile(r"\[([\w.\-]+#p\d+)\]")

# Split after . ! ? when the next sentence starts with a capital letter.
# ("3 months. [leave_policy.md#p5]" stays together, because "[" is not a capital.)
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def extract_citations(text: str) -> list[str]:
    """'... 14 days [leave_policy.md#p3].' -> ['leave_policy.md#p3']"""
    return CITATION.findall(text)


def is_refusal(text: str) -> bool:
    return text.strip().lower().startswith(REFUSAL.lower().rstrip("."))


def check_answer(text: str, allowed_ids: list[str]) -> list[str]:
    """Return a list of problems. An empty list means the answer passed every check."""
    if is_refusal(text):
        return []  # refusing is always allowed

    problems: list[str] = []
    cited = extract_citations(text)

    # Check 1: there must be at least one citation.
    if not cited:
        problems.append("The answer has no citations.")

    # Check 2: every citation must point to a source we actually gave the model.
    for cid in cited:
        if cid not in allowed_ids:
            problems.append(f"Cites [{cid}], which is not one of the provided sources.")

    # Check 3: every sentence must carry a citation.
    for sentence in SENTENCE_SPLIT.split(text.strip()):
        if sentence and not CITATION.search(sentence):
            problems.append(f"This sentence has no citation: \"{sentence}\"")

    return problems
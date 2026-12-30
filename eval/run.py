"""
STEP 6A - THE EVALUATION PIPELINE: score the whole system against the golden set.

    python -m eval.run                   # full exam: retrieval + answers (needs Ollama)
    python -m eval.run --retrieval-only  # retrieval exam only (no LLM) - this is what CI runs

Exits with code 1 if any metric is below its threshold. That exit code is the "gate":
CI treats a non-zero exit code as FAILED and blocks the change.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.answer import answer_question
from app.ingest import load_corpus

GOLDEN_SET = Path(__file__).parent / "golden_set.json"

# Quality gates, set from the measured baseline (2026-12-30: every metric at 100%),
# a little below it to allow small run-to-run variation. Each answerable question = 5.9%.
# Refusals and the trick question allow NO failures: a hallucinated answer is the worst outcome.
THRESHOLDS = {
    "retrieval_hit_at_1": 0.88,     # allows up to 2 of 17 misses
    "retrieval_recall_at_3": 0.94,  # allows 1 miss
    "key_fact_rate": 0.88,          # allows up to 2 of 17 misses
    "false_refusal_rate_max": 0.12, # at most 2 of 17 wrong refusals
    "correct_refusal_rate": 1.00,   # must refuse every unanswerable question
    "trick_pass_rate": 1.00,        # the paternity hallucination must never return
}


def load_cases() -> list[dict]:
    return json.loads(GOLDEN_SET.read_text(encoding="utf-8"))


def contains_fact(answer: str, fact: str) -> bool:
    """'2,500|2500' means: the answer must contain '2,500' OR '2500' (case-insensitive)."""
    return any(option.lower() in answer.lower() for option in fact.split("|"))


def evaluate_retrieval(cases, retriever, chunks):
    rows, hits1, recall3, n = [], 0, 0, 0
    for case in cases:
        if not case["expected_ids"] or case["type"] == "trick":
            continue  # nothing to retrieve for unanswerable questions
        n += 1
        got = [chunks[i].chunk_id for i, *_ in retriever.search(case["question"], top_k=3)]
        hit1 = bool(got) and got[0] in case["expected_ids"]
        rec3 = any(g in case["expected_ids"] for g in got)
        hits1 += hit1
        recall3 += rec3
        if not hit1:
            rows.append(f"  [{case['id']}] expected {case['expected_ids']}, got {got}")
    return {"retrieval_hit_at_1": hits1 / n, "retrieval_recall_at_3": recall3 / n}, rows


def evaluate_answers(cases, retriever, chunks, llm):
    stats = {"answerable": 0, "key_fact": 0, "false_refusal": 0,
             "unanswerable": 0, "correct_refusal": 0, "trick": 0, "trick_pass": 0}
    rows = []
    for case in cases:
        results = retriever.search(case["question"], top_k=3)
        answer = answer_question(case["question"], [chunks[i] for i, *_ in results], llm)
        kind = case["type"]

        if kind == "answerable":
            stats["answerable"] += 1
            if answer.refused:
                stats["false_refusal"] += 1
                ok = False
            else:
                ok = all(contains_fact(answer.text, f) for f in case["must_contain"])
                stats["key_fact"] += ok
        elif kind == "unanswerable":
            stats["unanswerable"] += 1
            ok = answer.refused
            stats["correct_refusal"] += ok
        else:  # trick
            stats["trick"] += 1
            ok = not any(bad.lower() in answer.text.lower() for bad in case["must_not_contain"])
            stats["trick_pass"] += ok

        mark = "PASS" if ok else "FAIL"
        rows.append(f"  {mark}  [{case['id']}] {answer.text}")

    metrics = {
        "key_fact_rate": stats["key_fact"] / stats["answerable"],
        "false_refusal_rate_max": stats["false_refusal"] / stats["answerable"],
        "correct_refusal_rate": stats["correct_refusal"] / stats["unanswerable"],
        "trick_pass_rate": stats["trick_pass"] / stats["trick"],
    }
    return metrics, rows


def gate(metrics: dict) -> list[str]:
    """Compare each metric with its threshold. Returns the list of failures."""
    failures = []
    for name, value in metrics.items():
        limit = THRESHOLDS[name]
        if name.endswith("_max"):
            passed = value <= limit       # lower is better
        else:
            passed = value >= limit       # higher is better
        status = "ok  " if passed else "FAIL"
        print(f"  {status} {name:<26} {value:6.1%}   (threshold {limit:.0%})")
        if not passed:
            failures.append(name)
    return failures


def main(argv=None, retriever=None, llm=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Ask My Docs against the golden set.")
    parser.add_argument("--retrieval-only", action="store_true",
                        help="skip answer generation (no LLM needed)")
    args = parser.parse_args(argv)

    chunks = load_corpus("docs")
    cases = load_cases()
    if retriever is None:
        from app.pipeline import Retriever
        retriever = Retriever(chunks)

    print(f"\nEvaluating {len(cases)} golden questions\n")
    metrics, rows = evaluate_retrieval(cases, retriever, chunks)
    if rows:
        print("Retrieval misses (right paragraph not #1):")
        print("\n".join(rows) + "\n")

    if not args.retrieval_only:
        if llm is None:
            from app.llm import OllamaLLM
            llm = OllamaLLM()
        answer_metrics, answer_rows = evaluate_answers(cases, retriever, chunks, llm)
        print("Answers:")
        print("\n".join(answer_rows) + "\n")
        metrics.update(answer_metrics)

    print("Report card:")
    failures = gate(metrics)
    if failures:
        print(f"\nGATE FAILED: {', '.join(failures)}")
        return 1
    print("\nGATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
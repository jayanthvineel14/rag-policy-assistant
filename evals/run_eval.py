"""Offline evaluation against a golden question set.

Metrics
- retrieval_recall@k: the expected document appears in the top-k hits
- mrr: mean reciprocal rank of the expected document
- answer_term_hit: the answer contains every expected term
- citation_precision: cited sources come from the expected document
- abstention: unanswerable questions get the "not enough information" reply

Run: python -m evals.run_eval  (exit code 1 if a threshold is missed, for CI)
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

from app.config import settings
from app.generation.generator import NO_ANSWER
from app.pipeline import RagPipeline

THRESHOLDS = {
    "retrieval_recall@k": 0.9,
    "mrr": 0.7,
    "answer_term_hit": 0.85,
    "citation_precision": 0.85,
    "abstention": 1.0,
}
GOLDEN = Path(__file__).with_name("golden.jsonl")


def evaluate(rag: RagPipeline) -> dict[str, float]:
    cases = [json.loads(line) for line in GOLDEN.read_text().splitlines() if line.strip()]
    answerable = [c for c in cases if c["expected_doc"]]
    unanswerable = [c for c in cases if not c["expected_doc"]]
    recall = rr = terms = cite_ok = cite_total = 0.0

    for case in answerable:
        hits = rag.retrieve(case["question"], case["access"])
        docs = [h.chunk.doc_id for h in hits]
        if case["expected_doc"] in docs:
            recall += 1
            rr += 1 / (docs.index(case["expected_doc"]) + 1)
        result = rag.ask(case["question"], case["access"])
        if all(t.lower() in result.answer.lower() for t in case["expected_terms"]):
            terms += 1
        for c in result.citations:
            cite_total += 1
            cite_ok += c["doc_id"] == case["expected_doc"]

    abstained = sum(rag.ask(c["question"], c["access"]).answer == NO_ANSWER for c in unanswerable)
    n = len(answerable)
    return {
        "retrieval_recall@k": recall / n,
        "mrr": rr / n,
        "answer_term_hit": terms / n,
        "citation_precision": cite_ok / cite_total if cite_total else 0.0,
        "abstention": abstained / len(unanswerable) if unanswerable else 1.0,
    }


def main() -> int:
    rag = RagPipeline(replace(settings, index_path=Path("data/eval-index.json")), rebuild=True)
    scores = evaluate(rag)
    failed = False
    for metric, value in scores.items():
        ok = value >= THRESHOLDS[metric]
        failed |= not ok
        print(f"{'PASS' if ok else 'FAIL'}  {metric:<20} {value:.2f}  (min {THRESHOLDS[metric]:.2f})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

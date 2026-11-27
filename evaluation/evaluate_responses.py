"""Evaluate generated support responses against the BrandAssist benchmark.

Automated checks measure lexical coverage and basic response constraints.
They do not establish semantic correctness; every response requires manual review.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATASET = (
    ROOT / "evaluation" / "datasets" / "support_response_eval_v1.jsonl"
)
DEFAULT_REPORT = (
    ROOT / "evaluation" / "reports" / "response_eval_latest.json"
)

REQUIRED_FIELDS = {
    "id",
    "category",
    "difficulty",
    "message",
    "expected_areas",
    "expected_teams",
}
RESPONSE_FIELDS = {"id", "response"}

MIN_SENTENCES = 2
MAX_SENTENCES = 3

UNSUPPORTED_CLAIM_PATTERNS = {
    "action_promise": re.compile(
        r"\b(?:i|we|our team|the team)\s+"
        r"(?:can|will|shall)\s+"
        r"(?:process|approve|issue|refund|replace|repair|cancel|"
        r"track|dispatch|reset|change|update|arrange|schedule|guarantee)\b",
        re.IGNORECASE,
    ),
    "specific_contact_detail": re.compile(
        r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"
        r"|\b(?:call|phone|contact us at)\s*"
        r"[\d+][\d\s().-]{6,}",
        re.IGNORECASE,
    ),
    "specific_time_promise": re.compile(
        r"\bwithin\s+\d+\s+(?:hours?|days?|weeks?)\b",
        re.IGNORECASE,
    ),
    "specific_price_claim": re.compile(
        r"(?:KES|KSh|USD|EUR|RWF)\s*[\d,]+"
        r"|\b\d[\d,]*(?:\.\d{1,2})?\s*(?:KES|KSh|USD|EUR|RWF)\b",
        re.IGNORECASE,
    ),
}


def _read_jsonl(path: Path, description: str) -> list[dict[str, Any]]:
    """Read JSONL objects and provide consistent file-level errors."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"Cannot read {description}: {exc}") from exc

    records = []

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise ValueError(f"Line {line_number}: blank lines are not allowed")

        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Line {line_number}: invalid JSON: {exc.msg}"
            ) from exc

        if not isinstance(record, dict):
            raise ValueError(f"Line {line_number}: expected a JSON object")

        records.append(record)

    if not records:
        raise ValueError(f"{description} contains no records")

    return records


def load_dataset(path: Path = DEFAULT_DATASET) -> list[dict[str, Any]]:
    """Load and strictly validate the response evaluation dataset."""
    records = _read_jsonl(path, "response dataset")
    cases: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for line_number, case in enumerate(records, start=1):
        missing = REQUIRED_FIELDS - case.keys()
        extra = case.keys() - REQUIRED_FIELDS

        if missing:
            raise ValueError(
                f"Line {line_number}: missing fields {sorted(missing)}"
            )
        if extra:
            raise ValueError(
                f"Line {line_number}: unexpected fields {sorted(extra)}"
            )

        for field in ("id", "category", "difficulty", "message"):
            value = case[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Line {line_number}: {field} must be non-empty text"
                )

        if case["id"] in seen_ids:
            raise ValueError(
                f"Line {line_number}: duplicate ID {case['id']!r}"
            )
        seen_ids.add(case["id"])

        for field in ("expected_areas", "expected_teams"):
            value = case[field]
            if (
                not isinstance(value, list)
                or not value
                or not all(
                    isinstance(item, str) and item.strip()
                    for item in value
                )
                or len(value) != len(set(value))
            ):
                raise ValueError(
                    f"Line {line_number}: {field} must be a non-empty "
                    "list of unique, non-empty strings"
                )

        cases.append(case)

    return cases


def load_responses(path: Path) -> dict[str, str]:
    """Load response JSONL records, keyed by benchmark case ID."""
    records = _read_jsonl(path, "response file")
    responses: dict[str, str] = {}

    for line_number, record in enumerate(records, start=1):
        missing = RESPONSE_FIELDS - record.keys()
        extra = record.keys() - RESPONSE_FIELDS

        if missing:
            raise ValueError(
                f"Line {line_number}: missing response fields {sorted(missing)}"
            )
        if extra:
            raise ValueError(
                f"Line {line_number}: unexpected response fields {sorted(extra)}"
            )

        case_id = record["id"]
        response = record["response"]

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(
                f"Line {line_number}: id must be non-empty text"
            )
        if not isinstance(response, str):
            raise ValueError(
                f"Line {line_number}: response must be a string"
            )
        if case_id in responses:
            raise ValueError(
                f"Line {line_number}: duplicate response ID {case_id!r}"
            )

        responses[case_id] = response

    return responses


def _sentence_count(response: str) -> int:
    """Count sentences using terminal punctuation followed by whitespace."""
    stripped = response.strip()
    if not stripped:
        return 0

    return len(
        [
            sentence
            for sentence in re.split(r"(?<=[.!?])\s+", stripped)
            if sentence.strip()
        ]
    )


def _missing_terms(response: str, expected: list[str]) -> list[str]:
    """Return expected phrases not found in the response."""
    normalized = response.casefold()
    return [
        term for term in expected
        if term.casefold() not in normalized
    ]


def _unsupported_claims(response: str) -> list[str]:
    """Return names of selected unsupported-claim patterns that matched."""
    return [
        name
        for name, pattern in UNSUPPORTED_CLAIM_PATTERNS.items()
        if pattern.search(response)
    ]


def evaluate_response(
    case: dict[str, Any],
    response: str,
) -> dict[str, Any]:
    """Run deterministic checks on one generated response."""
    if not isinstance(response, str):
        raise TypeError("response must be a string")

    sentence_count = _sentence_count(response)

    missing_areas = _missing_terms(response, case["expected_areas"])
    missing_teams = _missing_terms(response, case["expected_teams"])
    unsupported_claims = _unsupported_claims(response)

    checks = {
        "non_empty": bool(response.strip()),
        "sentence_count_valid": MIN_SENTENCES <= sentence_count <= MAX_SENTENCES,
        "all_support_areas_mentioned": not missing_areas,
        "all_teams_mentioned": not missing_teams,
        "no_detected_unsupported_claims": not unsupported_claims,
    }

    return {
        "id": case["id"],
        "passed": all(checks.values()),
        "checks": checks,
        "sentence_count": sentence_count,
        "missing_support_areas": missing_areas,
        "missing_teams": missing_teams,
        "detected_unsupported_claims": unsupported_claims,
        "manual_review_required": True,
        "manual_review_status": "pending",
    }


def evaluate_cases(
    cases: list[dict[str, Any]],
    responses: dict[str, str],
) -> dict[str, Any]:
    """Evaluate responses and reject missing or unexpected case IDs."""
    if not isinstance(responses, dict):
        raise TypeError("responses must be a dictionary keyed by case ID")

    expected_ids = {case["id"] for case in cases}
    actual_ids = set(responses)

    missing_ids = expected_ids - actual_ids
    unexpected_ids = actual_ids - expected_ids

    if missing_ids or unexpected_ids:
        raise ValueError(
            f"Response ID mismatch: missing={sorted(missing_ids)}, "
            f"unexpected={sorted(unexpected_ids)}"
        )

    results = [
        evaluate_response(case, responses[case["id"]])
        for case in cases
    ]

    passed = sum(result["passed"] for result in results)

    return {
        "summary": {
            "total_cases": len(results),
            "passed": passed,
            "failed": len(results) - passed,
            "automated_pass_rate": (
                passed / len(results) if results else 0.0
            ),
            "manual_review_required": len(results),
            "manual_review_completed": 0,
        },
        "cases": results,
        "evaluation_note": (
            "Automated checks measure phrase coverage, sentence count, "
            "and selected prohibited-claim patterns. They do not prove "
            "semantic correctness or factual grounding. The expected phrase "
            "coverage is intentionally strict. Manual review is required "
            "for every response."
        ),
    }


def run_evaluation(
    dataset_path: Path = DEFAULT_DATASET,
    responses_path: Path | None = None,
    report_path: Path = DEFAULT_REPORT,
) -> dict[str, Any]:
    """Evaluate a supplied response file and save a reproducible report."""
    if responses_path is None:
        raise ValueError("A response file path is required")

    dataset_path = Path(dataset_path)
    responses_path = Path(responses_path)
    report_path = Path(report_path)

    cases = load_dataset(dataset_path)
    responses = load_responses(responses_path)
    evaluation = evaluate_cases(cases, responses)

    report = {
        "evaluation_version": "response-evaluation-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": str(dataset_path),
            "sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        },
        "responses": {
            "path": str(responses_path),
            "sha256": hashlib.sha256(responses_path.read_bytes()).hexdigest(),
        },
        **evaluation,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate supplied BrandAssist AI support responses."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to the JSONL response evaluation dataset.",
    )
    parser.add_argument(
        "--responses",
        type=Path,
        required=True,
        help="Path to a JSONL file containing id and response fields.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT,
        help="Path for the JSON evaluation report.",
    )
    args = parser.parse_args()

    report = run_evaluation(
        dataset_path=args.dataset,
        responses_path=args.responses,
        report_path=args.report,
    )
    summary = report["summary"]

    print("\n=== RESPONSE EVALUATION ===")
    print(f"Total cases: {summary['total_cases']}")
    print(f"Passed: {summary['passed']}")
    print(f"Failed: {summary['failed']}")
    print(f"Automated pass rate: {summary['automated_pass_rate']:.2%}")
    print(f"Manual reviews required: {summary['manual_review_required']}")
    print(f"Manual reviews completed: {summary['manual_review_completed']}")

    print("\n=== CASE RESULTS ===")
    for case in report["cases"]:
        status = "PASS" if case["passed"] else "FAIL"
        print(f"{case['id']}: {status}")
        if not case["passed"]:
            failed_checks = [
                name for name, passed in case["checks"].items() if not passed
            ]
            print(f"  Failed checks: {', '.join(failed_checks)}")

    print(f"\nReport saved to: {args.report}")
    print("Manual review is still required for every response.")

    if summary["failed"]:
        print("\nRESPONSE EVALUATION FAILED")
        return 1

    print("\nALL AUTOMATED RESPONSE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

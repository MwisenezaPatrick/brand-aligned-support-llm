import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_REVIEW = (
    ROOT / "evaluation" / "reviews" / "grounded_product_review_v1.json"
)
DEFAULT_DATASET = (
    ROOT / "evaluation" / "datasets" / "grounded_product_eval_v1.jsonl"
)

VALID_DECISIONS = {"pass", "fail"}
REQUIRED_CRITERIA = {
    "factual_correctness",
    "evidence_grounding",
    "completeness",
    "policy_compliance",
}


class ReviewValidationError(ValueError):
    """Raised when a semantic review fails validation."""


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise ReviewValidationError(f"File not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ReviewValidationError(
            f"Invalid JSON in {path}: {exc}"
        ) from exc

    if not isinstance(value, dict):
        raise ReviewValidationError(
            f"Expected a JSON object in {path}"
        )

    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError as exc:
        raise ReviewValidationError(f"File not found: {path}") from exc

    cases = []

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue

        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ReviewValidationError(
                f"Invalid JSONL at line {line_number}: {exc}"
            ) from exc

        if not isinstance(item, dict):
            raise ReviewValidationError(
                f"Line {line_number}: expected a JSON object"
            )

        cases.append(item)

    return cases


def unique_index(
    items: list[dict[str, Any]],
    source_name: str,
) -> dict[str, dict[str, Any]]:
    indexed = {}

    for position, item in enumerate(items, start=1):
        case_id = item.get("id")

        if not isinstance(case_id, str) or not case_id.strip():
            raise ReviewValidationError(
                f"{source_name}: item {position} has no valid case ID"
            )

        if case_id in indexed:
            raise ReviewValidationError(
                f"{source_name}: duplicate case ID {case_id}"
            )

        indexed[case_id] = item

    return indexed


def resolve_source_report(review: dict[str, Any]) -> Path:
    source_value = review.get("source_report")

    if not isinstance(source_value, str) or not source_value.strip():
        raise ReviewValidationError(
            "Review must contain a non-empty source_report path"
        )

    source_path = Path(source_value)

    if source_path.is_absolute():
        raise ReviewValidationError(
            "source_report must be a project-relative path"
        )

    resolved = (ROOT / source_path).resolve()

    if ROOT.resolve() not in resolved.parents:
        raise ReviewValidationError(
            "source_report resolves outside the project directory"
        )

    return resolved


def validate(
    review_path: Path,
    dataset_path: Path,
) -> dict[str, Any]:
    review = load_json(review_path)
    dataset = load_jsonl(dataset_path)

    if review.get("review") not in {"grounded_product_review_v1", "grounded_product_review_v2", "grounded_product_review_v3"}:
        raise ReviewValidationError("Unexpected review identifier")

    if review.get("review_status") != "preliminary":
        raise ReviewValidationError(
            "Review must remain marked as preliminary"
        )

    if review.get("human_confirmation_required") is False:
        raise ReviewValidationError(
            "Human confirmation must remain required"
        )

    reviewer = review.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ReviewValidationError("Reviewer information is missing")

    source_path = resolve_source_report(review)
    source_report = load_json(source_path)

    if source_report.get("benchmark") != "grounded_product_eval_v1":
        raise ReviewValidationError(
            "Source report has an unexpected benchmark identifier"
        )

    dataset_index = unique_index(dataset, "Dataset")
    source_index = unique_index(
        source_report.get("results", []),
        "Source report",
    )
    review_index = unique_index(
        review.get("results", []),
        "Review",
    )

    expected_ids = set(dataset_index)
    source_ids = set(source_index)
    review_ids = set(review_index)

    if expected_ids != source_ids:
        raise ReviewValidationError(
            "Dataset and source report case IDs do not match"
        )

    if expected_ids != review_ids:
        missing = sorted(expected_ids - review_ids)
        unexpected = sorted(review_ids - expected_ids)
        raise ReviewValidationError(
            f"Review case IDs do not match dataset. "
            f"Missing: {missing}; unexpected: {unexpected}"
        )

    passed = 0
    failed = 0

    for case_id in sorted(expected_ids):
        expected = dataset_index[case_id]
        source = source_index[case_id]
        item = review_index[case_id]

        if item.get("category") != expected.get("category"):
            raise ReviewValidationError(
                f"{case_id}: category does not match dataset"
            )

        if item.get("message") != expected.get("message"):
            raise ReviewValidationError(
                f"{case_id}: message does not match dataset"
            )

        if item.get("message") != source.get("message"):
            raise ReviewValidationError(
                f"{case_id}: message does not match source report"
            )

        if item.get("answer_reviewed") != source.get("answer"):
            raise ReviewValidationError(
                f"{case_id}: reviewed answer differs from source report"
            )

        if item.get("source_execution_pass") is not source.get(
            "execution_pass"
        ):
            raise ReviewValidationError(
                f"{case_id}: execution result differs from source report"
            )

        criteria = item.get("criteria")

        if not isinstance(criteria, dict):
            raise ReviewValidationError(
                f"{case_id}: criteria must be an object"
            )

        if set(criteria) != REQUIRED_CRITERIA:
            raise ReviewValidationError(
                f"{case_id}: missing or unexpected review criteria"
            )

        invalid = {
            key: value
            for key, value in criteria.items()
            if value not in VALID_DECISIONS
        }

        if invalid:
            raise ReviewValidationError(
                f"{case_id}: invalid criterion decisions: {invalid}"
            )

        expected_overall = (
            "pass"
            if all(value == "pass" for value in criteria.values())
            else "fail"
        )

        if item.get("overall") != expected_overall:
            raise ReviewValidationError(
                f"{case_id}: overall decision conflicts with criteria"
            )

        reason = item.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ReviewValidationError(
                f"{case_id}: review reason is missing"
            )

        if item.get("review_status") != (
            "preliminary_pending_human_confirmation"
        ):
            raise ReviewValidationError(
                f"{case_id}: human confirmation status is invalid"
            )

        if expected_overall == "pass":
            passed += 1
        else:
            failed += 1

    total = len(review_index)

    if total == 0:
        raise ReviewValidationError("Review contains no cases")

    scoring = review.get("scoring")

    if not isinstance(scoring, dict):
        raise ReviewValidationError("Missing scoring object")

    if scoring.get("total_cases") != total:
        raise ReviewValidationError("Scoring total_cases is incorrect")

    if scoring.get("preliminary_pass") != passed:
        raise ReviewValidationError("Scoring preliminary_pass is incorrect")

    if scoring.get("preliminary_fail") != failed:
        raise ReviewValidationError("Scoring preliminary_fail is incorrect")

    recorded_rate = scoring.get("preliminary_semantic_pass_rate")

    if (
        not isinstance(recorded_rate, (int, float))
        or isinstance(recorded_rate, bool)
        or not math.isclose(
            recorded_rate,
            passed / total,
            rel_tol=0,
            abs_tol=1e-12,
        )
    ):
        raise ReviewValidationError(
            "Preliminary semantic pass rate is incorrect"
        )

    if scoring.get("human_confirmed_cases") != 0:
        raise ReviewValidationError(
            "Human-confirmed count must remain zero until confirmation"
        )

    if scoring.get("human_confirmation_required") is not True:
        raise ReviewValidationError(
            "Human confirmation must remain required"
        )

    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "rate": passed / total,
        "source_report": source_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate a grounded product semantic review "
            "against its benchmark and source report."
        )
    )
    parser.add_argument(
        "--review",
        type=Path,
        default=DEFAULT_REVIEW,
        help="Path to the semantic review JSON",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to the benchmark JSONL dataset",
    )
    args = parser.parse_args()

    try:
        result = validate(args.review, args.dataset)
    except ReviewValidationError as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        return 1

    print("=== GROUNDED REVIEW VALIDATION ===")
    print("Review:             PASS")
    print("Dataset matching:   PASS")
    print("Source report:      PASS")
    print("Answer integrity:   PASS")
    print("Review criteria:    PASS")
    print("Scoring integrity:  PASS")
    print("Human-review state: PASS")
    print()
    print(f"Cases:              {result['total']}")
    print(f"Preliminary passes: {result['passed']}")
    print(f"Preliminary fails:  {result['failed']}")
    print(f"Preliminary rate:   {result['rate']:.1%}")
    print(f"Source report:      {result['source_report']}")
    print()
    print("Validation successful.")
    print("No files were modified.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

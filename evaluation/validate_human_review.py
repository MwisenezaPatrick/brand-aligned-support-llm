import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_REVIEW = (
    ROOT / "evaluation" / "reviews"
    / "grounded_product_human_review_v1.json"
)
DEFAULT_DATASET = (
    ROOT / "evaluation" / "datasets"
    / "grounded_product_eval_v1.jsonl"
)

EXPECTED_IDS = {
    "POS-01", "POS-02", "POS-03", "POS-04", "POS-05",
    "POS-06", "NEG-01", "NEG-02", "MIX-01",
}
VALID_DECISIONS = {"approve", "reject", "investigate"}


class HumanReviewValidationError(ValueError):
    pass


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HumanReviewValidationError(
            f"Cannot load JSON {path}: {exc}"
        ) from exc

    if not isinstance(value, dict):
        raise HumanReviewValidationError(
            f"Expected JSON object: {path}"
        )

    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise HumanReviewValidationError(
            f"Cannot read dataset {path}: {exc}"
        ) from exc

    items = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise HumanReviewValidationError(
                f"Invalid dataset JSON at line {number}: {exc}"
            ) from exc
        if not isinstance(item, dict):
            raise HumanReviewValidationError(
                f"Dataset line {number} is not an object"
            )
        items.append(item)

    return items


def resolve_project_file(value: Any, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise HumanReviewValidationError(
            f"{field} must be a non-empty project-relative path"
        )

    path = Path(value)
    if path.is_absolute():
        raise HumanReviewValidationError(
            f"{field} must not be absolute"
        )

    resolved = (ROOT / path).resolve()
    if ROOT.resolve() not in resolved.parents:
        raise HumanReviewValidationError(
            f"{field} resolves outside the project"
        )

    if not resolved.is_file():
        raise HumanReviewValidationError(
            f"{field} file does not exist: {value}"
        )

    return resolved


def unique_index(items: list[dict[str, Any]], label: str):
    index = {}
    for item in items:
        case_id = item.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise HumanReviewValidationError(
                f"{label} contains an invalid case ID"
            )
        if case_id in index:
            raise HumanReviewValidationError(
                f"{label} contains duplicate case ID: {case_id}"
            )
        index[case_id] = item
    return index


def validate(review_path: Path, dataset_path: Path):
    review = load_json(review_path)
    dataset_items = load_jsonl(dataset_path)

    if review.get("review") != "grounded_product_human_review_v1":
        raise HumanReviewValidationError(
            "Unexpected human-review identifier"
        )

    if review.get("review_status") != "completed":
        raise HumanReviewValidationError(
            "Human review is not marked completed"
        )

    reviewer = review.get("reviewer")
    if not isinstance(reviewer, str) or "human reviewer" not in reviewer.lower():
        raise HumanReviewValidationError(
            "Human reviewer provenance is missing"
        )

    timestamp = review.get("created_at_utc")
    if not isinstance(timestamp, str):
        raise HumanReviewValidationError("UTC timestamp is missing")
    try:
        parsed_timestamp = datetime.fromisoformat(
            timestamp.replace("Z", "+00:00")
        )
    except ValueError as exc:
        raise HumanReviewValidationError(
            "UTC timestamp is invalid"
        ) from exc
    if parsed_timestamp.tzinfo is None:
        raise HumanReviewValidationError(
            "Timestamp must include a timezone"
        )

    if review.get("dataset") != (
        "evaluation/datasets/grounded_product_eval_v1.jsonl"
    ):
        raise HumanReviewValidationError(
            "Unexpected dataset reference"
        )

    source_review_path = resolve_project_file(
        review.get("source_review"), "source_review"
    )
    source_report_path = resolve_project_file(
        review.get("source_report"), "source_report"
    )
    semantic_report_path = resolve_project_file(
        review.get("semantic_evaluation_report"),
        "semantic_evaluation_report",
    )

    source_review = load_json(source_review_path)
    source_report = load_json(source_report_path)
    load_json(semantic_report_path)

    if source_review.get("review") != "grounded_product_review_v3":
        raise HumanReviewValidationError(
            "Source review is not the expected preliminary review v3"
        )

    if source_review.get("review_status") != "preliminary":
        raise HumanReviewValidationError(
            "Source review must remain preliminary"
        )

    if source_review.get("source_report") != review.get("source_report"):
        raise HumanReviewValidationError(
            "Source report reference differs from preliminary review"
        )

    if source_review.get("semantic_evaluation_report") != (
        review.get("semantic_evaluation_report")
    ):
        raise HumanReviewValidationError(
            "Semantic report reference differs from preliminary review"
        )

    if source_report.get("benchmark") != "grounded_product_eval_v1":
        raise HumanReviewValidationError(
            "Unexpected benchmark identifier in source report"
        )

    dataset_index = unique_index(dataset_items, "Dataset")
    source_index = unique_index(
        source_report.get("results", []), "Source report"
    )
    preliminary_index = unique_index(
        source_review.get("results", []), "Preliminary review"
    )
    human_index = unique_index(
        review.get("results", []), "Human review"
    )

    for label, index in (
        ("Dataset", dataset_index),
        ("Source report", source_index),
        ("Preliminary review", preliminary_index),
        ("Human review", human_index),
    ):
        if set(index) != EXPECTED_IDS:
            raise HumanReviewValidationError(
                f"{label} does not contain exactly the nine expected cases"
            )

    counts = {"approve": 0, "reject": 0, "investigate": 0}

    for case_id in sorted(EXPECTED_IDS):
        dataset_case = dataset_index[case_id]
        source_case = source_index[case_id]
        preliminary_case = preliminary_index[case_id]
        human_case = human_index[case_id]

        for field in ("category", "message"):
            expected_value = dataset_case.get(field)
            if source_case.get(field) != expected_value:
                raise HumanReviewValidationError(
                    f"{case_id}: source {field} differs from dataset"
                )
            if human_case.get(field) != expected_value:
                raise HumanReviewValidationError(
                    f"{case_id}: human-review {field} differs from dataset"
                )

        if human_case.get("answer_reviewed") != source_case.get("answer"):
            raise HumanReviewValidationError(
                f"{case_id}: reviewed answer differs from benchmark answer"
            )

        if human_case.get("answer_reviewed") != (
            preliminary_case.get("answer_reviewed")
        ):
            raise HumanReviewValidationError(
                f"{case_id}: answer differs from preliminary review"
            )

        if human_case.get("source_execution_pass") is not (
            source_case.get("execution_pass")
        ):
            raise HumanReviewValidationError(
                f"{case_id}: execution result differs from source report"
            )

        decision = human_case.get("decision")
        if decision not in VALID_DECISIONS:
            raise HumanReviewValidationError(
                f"{case_id}: invalid human decision"
            )

        reason = human_case.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise HumanReviewValidationError(
                f"{case_id}: human review reason is missing"
            )

        if human_case.get("review_status") != "human_confirmed":
            raise HumanReviewValidationError(
                f"{case_id}: human confirmation status is invalid"
            )

        counts[decision] += 1

    scoring = review.get("scoring")
    if not isinstance(scoring, dict):
        raise HumanReviewValidationError("Scoring object is missing")

    if scoring.get("total_cases") != len(EXPECTED_IDS):
        raise HumanReviewValidationError("Incorrect total case count")

    for decision in VALID_DECISIONS:
        if scoring.get(
            {"approve": "approved", "reject": "rejected",
             "investigate": "investigate"}[decision]
        ) != counts[decision]:
            raise HumanReviewValidationError(
                f"Scoring count is incorrect for {decision}"
            )

    if scoring.get("human_confirmation_required") is not False:
        raise HumanReviewValidationError(
            "Human confirmation should be complete"
        )

    history = review.get("decision_history")
    if not isinstance(history, list):
        raise HumanReviewValidationError(
            "Decision history must be a list"
        )

    pos01_history = [
        item for item in history
        if isinstance(item, dict) and item.get("case_id") == "POS-01"
    ]

    if len(pos01_history) != 2:
        raise HumanReviewValidationError(
            "POS-01 must retain both original and corrected decisions"
        )

    if not (
        pos01_history[0].get("decision") == "reject"
        and pos01_history[0].get("status")
        == "superseded_by_corrected_human_decision"
        and pos01_history[1].get("decision") == "approve"
        and pos01_history[1].get("status")
        == "final_authoritative_decision"
        and human_index["POS-01"].get("decision") == "approve"
    ):
        raise HumanReviewValidationError(
            "POS-01 decision history is inconsistent"
        )

    limitations = review.get("limitations")
    if not isinstance(limitations, list) or len(limitations) < 3:
        raise HumanReviewValidationError(
            "Review limitations are missing or incomplete"
        )

    return {
        "total": len(EXPECTED_IDS),
        "counts": counts,
        "reviewer": reviewer,
        "source_report": source_report_path,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Validate the formal grounded product human review."
    )
    parser.add_argument("--review", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args()

    try:
        result = validate(args.review, args.dataset)
    except HumanReviewValidationError as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        return 1

    print("=== GROUNDED PRODUCT HUMAN REVIEW VALIDATION ===")
    print("Review identity:       PASS")
    print("Reviewer provenance:   PASS")
    print("Timestamp:             PASS")
    print("Source references:     PASS")
    print("Dataset matching:      PASS")
    print("Benchmark answers:     PASS")
    print("Execution integrity:   PASS")
    print("Human decisions:       PASS")
    print("Decision reasons:      PASS")
    print("POS-01 decision history: PASS")
    print("Scoring integrity:     PASS")
    print("Human-review state:    PASS")
    print()
    print(f"Cases:                 {result['total']}")
    print(f"Approved:              {result['counts']['approve']}")
    print(f"Rejected:              {result['counts']['reject']}")
    print(f"Investigate:           {result['counts']['investigate']}")
    print(f"Reviewer:              {result['reviewer']}")
    print(f"Source report:         {result['source_report']}")
    print()
    print("Validation successful.")
    print("No files were modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

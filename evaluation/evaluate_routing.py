"""Evaluate rules-based support routing against a JSONL benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from training.inference.brand import DEFAULT_PROFILE_PATH, load_profile
from training.inference.routing import classify_message


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "evaluation" / "datasets" / "support_eval_v1.jsonl"
DEFAULT_REPORT = ROOT / "evaluation" / "reports" / "routing_eval_latest.json"

REQUIRED_FIELDS = {
    "id",
    "category",
    "difficulty",
    "message",
    "expected_status",
    "expected_topics",
    "expected_team_keys",
    "expected_response_mode",
    "forbidden_claims",
}

STATUS_MODES = {
    "routed": {"exact_escalation"},
    "ambiguous": {"pipeline_ambiguous"},
    "ordinary": {"model_generated", "python_deterministic"},
}


def load_dataset(path: Path) -> list[dict[str, Any]]:
    """Load and validate evaluation cases from JSONL."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"Cannot read evaluation dataset: {exc}") from exc

    cases: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise ValueError(f"Line {line_number}: blank lines are not allowed")

        try:
            case = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Line {line_number}: invalid JSON: {exc.msg}"
            ) from exc

        if not isinstance(case, dict):
            raise ValueError(f"Line {line_number}: expected a JSON object")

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

        for field in (
            "id",
            "category",
            "difficulty",
            "message",
            "expected_status",
            "expected_response_mode",
        ):
            value = case[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Line {line_number}: {field} must be non-empty text"
                )

        case_id = case["id"]
        if case_id in seen_ids:
            raise ValueError(f"Line {line_number}: duplicate ID {case_id!r}")
        seen_ids.add(case_id)

        for field in (
            "expected_topics",
            "expected_team_keys",
            "forbidden_claims",
        ):
            value = case[field]
            if not isinstance(value, list) or not all(
                isinstance(item, str) and item.strip() for item in value
            ):
                raise ValueError(
                    f"Line {line_number}: {field} must be a list of non-empty strings"
                )

        status = case["expected_status"]
        if status not in STATUS_MODES:
            raise ValueError(
                f"Line {line_number}: unsupported status {status!r}"
            )

        if case["expected_response_mode"] not in STATUS_MODES[status]:
            raise ValueError(
                f"Line {line_number}: response mode does not match status"
            )

        if status == "routed":
            if not case["expected_topics"] or not case["expected_team_keys"]:
                raise ValueError(
                    f"Line {line_number}: routed cases need topics and teams"
                )
        elif case["expected_topics"] or case["expected_team_keys"]:
            raise ValueError(
                f"Line {line_number}: non-routed cases cannot specify topics or teams"
            )

        cases.append(case)

    if not cases:
        raise ValueError("Evaluation dataset contains no cases")

    return cases


def _label_metrics(
    expected_by_case: list[list[str]],
    actual_by_case: list[list[str]],
) -> dict[str, float]:
    """Calculate micro metrics and exact-set accuracy for multi-label results."""
    true_positive = 0
    false_positive = 0
    false_negative = 0
    exact_matches = 0

    for expected, actual in zip(expected_by_case, actual_by_case):
        expected_set = set(expected)
        actual_set = set(actual)

        true_positive += len(expected_set & actual_set)
        false_positive += len(actual_set - expected_set)
        false_negative += len(expected_set - actual_set)
        exact_matches += expected_set == actual_set

    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative

    precision = (
        true_positive / precision_denominator
        if precision_denominator else 0.0
    )
    recall = (
        true_positive / recall_denominator
        if recall_denominator else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "exact_match_rate": exact_matches / len(expected_by_case),
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1,
    }


def _status_metrics(
    expected: list[str], actual: list[str]
) -> dict[str, Any]:
    """Calculate accuracy and one-vs-rest metrics for each status."""
    labels = sorted(STATUS_MODES)
    per_class: dict[str, dict[str, float]] = {}

    for label in labels:
        tp = sum(e == label and a == label for e, a in zip(expected, actual))
        fp = sum(e != label and a == label for e, a in zip(expected, actual))
        fn = sum(e == label and a != label for e, a in zip(expected, actual))

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    return {
        "accuracy": sum(e == a for e, a in zip(expected, actual)) / len(expected),
        "per_class": per_class,
        "confusion_matrix": {
            expected_label: {
                actual_label: sum(
                    e == expected_label and a == actual_label
                    for e, a in zip(expected, actual)
                )
                for actual_label in labels
            }
            for expected_label in labels
        },
    }


def evaluate_cases(
    cases: list[dict[str, Any]], profile: Any
) -> dict[str, Any]:
    """Run the routing classifier and compare each result with its expected labels."""
    results = []

    expected_statuses = []
    actual_statuses = []
    expected_topics = []
    actual_topics = []
    expected_teams = []
    actual_teams = []

    for case in cases:
        decision = classify_message(case["message"], profile)

        expected_status = case["expected_status"]
        expected_topic_list = case["expected_topics"]
        expected_team_list = case["expected_team_keys"]

        actual_topic_list = list(decision.topics)
        actual_team_list = list(decision.team_keys)

        status_match = decision.status == expected_status
        topics_match = set(actual_topic_list) == set(expected_topic_list)
        teams_match = set(actual_team_list) == set(expected_team_list)
        passed = status_match and topics_match and teams_match

        expected_statuses.append(expected_status)
        actual_statuses.append(decision.status)
        expected_topics.append(expected_topic_list)
        actual_topics.append(actual_topic_list)
        expected_teams.append(expected_team_list)
        actual_teams.append(actual_team_list)

        results.append({
            "id": case["id"],
            "category": case["category"],
            "message": case["message"],
            "passed": passed,
            "checks": {
                "status_match": status_match,
                "topics_match": topics_match,
                "teams_match": teams_match,
            },
            "expected": {
                "status": expected_status,
                "topics": expected_topic_list,
                "team_keys": expected_team_list,
            },
            "actual": {
                "status": decision.status,
                "topics": actual_topic_list,
                "team_keys": actual_team_list,
                "response": decision.response,
            },
        })

    passed_count = sum(result["passed"] for result in results)
    category_counts = Counter(case["category"] for case in cases)
    category_results = {}

    for category in sorted(category_counts):
        category_cases = [
            result for result in results if result["category"] == category
        ]
        category_results[category] = {
            "total": len(category_cases),
            "passed": sum(item["passed"] for item in category_cases),
            "failed": sum(not item["passed"] for item in category_cases),
        }

    return {
        "summary": {
            "total_cases": len(cases),
            "passed": passed_count,
            "failed": len(cases) - passed_count,
            "exact_case_accuracy": passed_count / len(cases),
        },
        "metrics": {
            "status": _status_metrics(expected_statuses, actual_statuses),
            "topics": _label_metrics(expected_topics, actual_topics),
            "teams": _label_metrics(expected_teams, actual_teams),
        },
        "category_results": category_results,
        "cases": results,
    }


def run_evaluation(
    dataset_path: Path = DEFAULT_DATASET,
    report_path: Path = DEFAULT_REPORT,
    profile_path: Path = DEFAULT_PROFILE_PATH,
) -> dict[str, Any]:
    """Load inputs, run evaluation, and save a reproducible JSON report."""
    dataset_path = Path(dataset_path)
    report_path = Path(report_path)
    profile_path = Path(profile_path)

    cases = load_dataset(dataset_path)
    profile = load_profile(profile_path)
    evaluation = evaluate_cases(cases, profile)

    dataset_sha256 = hashlib.sha256(dataset_path.read_bytes()).hexdigest()

    report = {
        "evaluation_version": "routing-evaluation-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": str(dataset_path),
            "sha256": dataset_sha256,
        },
        "profile": {
            "path": str(profile_path),
            "version": profile.profile_version,
            "sha256": profile.file_sha256,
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
        description="Evaluate BrandAssist AI support routing."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to the JSONL evaluation dataset.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT,
        help="Path for the JSON evaluation report.",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=DEFAULT_PROFILE_PATH,
        help="Path to the brand profile YAML file.",
    )
    args = parser.parse_args()

    report = run_evaluation(args.dataset, args.report, args.profile)
    summary = report["summary"]

    print("\n=== ROUTING EVALUATION ===")
    print(f"Total cases: {summary['total_cases']}")
    print(f"Passed: {summary['passed']}")
    print(f"Failed: {summary['failed']}")
    print(f"Exact case accuracy: {summary['exact_case_accuracy']:.2%}")

    print("\n=== STATUS ACCURACY ===")
    print(f"{report['metrics']['status']['accuracy']:.2%}")

    print("\n=== TOPIC METRICS (MICRO) ===")
    for metric, value in report["metrics"]["topics"].items():
        print(f"{metric}: {value:.2%}")

    print("\n=== TEAM METRICS (MICRO) ===")
    for metric, value in report["metrics"]["teams"].items():
        print(f"{metric}: {value:.2%}")

    print("\n=== CATEGORY RESULTS ===")
    for category, values in report["category_results"].items():
        print(
            f"{category}: {values['passed']}/{values['total']} passed"
        )

    print(f"\nReport saved to: {args.report}")

    if summary["failed"]:
        print("\nFAILED CASES:")
        for case in report["cases"]:
            if not case["passed"]:
                print(
                    f"- {case['id']}: "
                    f"expected={case['expected']}; actual={case['actual']}"
                )
        return 1

    print("\nALL ROUTING CASES PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

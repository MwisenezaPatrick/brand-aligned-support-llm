import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REVIEW = ROOT / "evaluation/reviews/grounded_product_human_review_v2.json"
V1_REVIEW = ROOT / "evaluation/reviews/grounded_product_human_review_v1.json"
DATASET = ROOT / "evaluation/datasets/grounded_product_eval_v2.jsonl"
REPORT = ROOT / "evaluation/reports/grounded_product_eval_20261201T170712Z.json"
SEMANTIC = ROOT / "evaluation/reports/semantic_grounding_v2_20261201T170712Z_rechecked.json"

EXPECTED_IDS = {
    "POS-01", "POS-02", "POS-03", "POS-04", "POS-05",
    "POS-06", "NEG-01", "NEG-02", "MIX-01",
    "POS-07", "POS-08", "POS-09", "NEG-03", "NEG-04", "MIX-02",
}

NEW_IDS = {"POS-07", "POS-08", "POS-09", "NEG-03", "NEG-04", "MIX-02"}
VALID_DECISIONS = {"approve", "reject", "investigate"}


class ValidationError(ValueError):
    pass


def load_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationError(f"Cannot load {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValidationError(f"Expected JSON object: {path}")
    return value


def load_jsonl(path):
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise ValidationError(f"Cannot read {path}: {exc}") from exc

    items = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValidationError(
                f"Invalid JSON on dataset line {number}: {exc}"
            ) from exc
        if not isinstance(item, dict):
            raise ValidationError(f"Dataset line {number} is not an object")
        items.append(item)
    return items


def index_unique(items, label):
    index = {}
    for item in items:
        case_id = item.get("id")
        if not isinstance(case_id, str) or not case_id:
            raise ValidationError(f"{label}: invalid case ID")
        if case_id in index:
            raise ValidationError(f"{label}: duplicate case ID {case_id}")
        index[case_id] = item
    return index


def main():
    review = load_json(REVIEW)
    v1 = load_json(V1_REVIEW)
    report = load_json(REPORT)
    semantic = load_json(SEMANTIC)
    dataset_items = load_jsonl(DATASET)

    if review.get("review") != "grounded_product_human_review_v2":
        raise ValidationError("Incorrect v2 review identifier")
    if review.get("review_status") != "completed":
        raise ValidationError("Review is not marked completed")

    reviewer = review.get("reviewer")
    if not isinstance(reviewer, str) or "human reviewer" not in reviewer.lower():
        raise ValidationError("Human reviewer provenance is missing")

    timestamp = review.get("created_at_utc")
    if not isinstance(timestamp, str):
        raise ValidationError("Review timestamp is missing")
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValidationError("Review timestamp is invalid") from exc
    if parsed.tzinfo is None:
        raise ValidationError("Review timestamp must include a timezone")

    expected_refs = {
        "source_review": "evaluation/reviews/grounded_product_human_review_v1.json",
        "source_report": "evaluation/reports/grounded_product_eval_20261201T170712Z.json",
        "semantic_evaluation_report": (
            "evaluation/reports/semantic_grounding_v2_20261201T170712Z_rechecked.json"
        ),
        "dataset": "evaluation/datasets/grounded_product_eval_v2.jsonl",
    }
    for field, expected in expected_refs.items():
        if review.get(field) != expected:
            raise ValidationError(f"Incorrect {field} reference")

    if v1.get("review_status") != "completed":
        raise ValidationError("The source v1 human review is not completed")
    if report.get("benchmark") != "grounded_product_eval_v2":
        raise ValidationError("Benchmark report is not v2")
    semantic_dataset = str(semantic.get("dataset", "")).replace("\\", "/")
    semantic_source = str(semantic.get("source_report", "")).replace("\\", "/")

    if semantic_dataset != expected_refs["dataset"]:
        raise ValidationError("Semantic report references a different dataset")
    if semantic_source != expected_refs["source_report"]:
        raise ValidationError("Semantic report references a different benchmark report")

    dataset = index_unique(dataset_items, "Dataset")
    source = index_unique(report.get("results", []), "Benchmark report")
    semantic_results = index_unique(semantic.get("results", []), "Semantic report")
    human = index_unique(review.get("results", []), "Human review")
    previous = index_unique(v1.get("results", []), "V1 human review")

    for label, items in (
        ("Dataset", dataset),
        ("Benchmark report", source),
        ("Semantic report", semantic_results),
        ("Human review", human),
    ):
        if set(items) != EXPECTED_IDS:
            raise ValidationError(f"{label} does not contain exactly 15 expected cases")

    if set(previous) != EXPECTED_IDS - NEW_IDS:
        raise ValidationError("V1 review does not contain the expected original nine cases")

    counts = {"approve": 0, "reject": 0, "investigate": 0}

    for case_id in sorted(EXPECTED_IDS):
        d = dataset[case_id]
        s = source[case_id]
        sem = semantic_results[case_id]
        h = human[case_id]

        for field in ("category", "message"):
            if s.get(field) != d.get(field):
                raise ValidationError(f"{case_id}: benchmark {field} differs from dataset")
            if h.get(field) != d.get(field):
                raise ValidationError(f"{case_id}: human-review {field} differs from dataset")

        if h.get("answer_reviewed") != s.get("answer"):
            raise ValidationError(f"{case_id}: reviewed answer differs from actual answer")
        if h.get("source_execution_pass") is not s.get("execution_pass"):
            raise ValidationError(f"{case_id}: execution result differs from benchmark")
        if sem.get("answer") != s.get("answer"):
            raise ValidationError(f"{case_id}: semantic answer differs from benchmark")
        if sem.get("outcome") != "pass":
            raise ValidationError(f"{case_id}: semantic evaluation did not pass")

        decision = h.get("decision")
        if decision not in VALID_DECISIONS:
            raise ValidationError(f"{case_id}: invalid decision")

        reason = h.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValidationError(f"{case_id}: missing decision reason")

        if h.get("review_status") != "human_confirmed":
            raise ValidationError(f"{case_id}: not marked human_confirmed")

        if case_id in NEW_IDS and decision != "approve":
            raise ValidationError(f"{case_id}: new user-submitted decision should be approve")

        if case_id not in NEW_IDS:
            old = previous[case_id]
            for field in ("answer_reviewed", "decision", "reason", "category", "message"):
                if h.get(field) != old.get(field):
                    raise ValidationError(f"{case_id}: carried-forward v1 {field} changed")
            if h.get("review_status") != old.get("review_status"):
                raise ValidationError(f"{case_id}: v1 confirmation status changed")

        counts[decision] += 1

    scoring = review.get("scoring")
    if not isinstance(scoring, dict):
        raise ValidationError("Scoring object is missing")

    expected_scoring = {
        "total_cases": 15,
        "approved": counts["approve"],
        "rejected": counts["reject"],
        "investigate": counts["investigate"],
        "human_confirmation_required": False,
    }
    if scoring != expected_scoring:
        raise ValidationError("Scoring totals do not match the 15 decisions")

    history = review.get("decision_history")
    if history != v1.get("decision_history"):
        raise ValidationError("V1 decision history was not preserved")

    limitations = review.get("limitations")
    if not isinstance(limitations, list) or len(limitations) < 4:
        raise ValidationError("Review limitations are incomplete")

    print("=== V2 HUMAN REVIEW VALIDATION ===")
    print("Review identity:              PASS")
    print("Reviewer provenance:          PASS")
    print("Timestamp:                    PASS")
    print("Source references:            PASS")
    print("Dataset and benchmark IDs:    PASS")
    print("Actual answer integrity:      PASS")
    print("Semantic outcomes:            PASS")
    print("Human decisions and reasons:  PASS")
    print("Original v1 decisions:        PASS")
    print("Decision history:             PASS")
    print("Scoring integrity:            PASS")
    print("Limitations:                  PASS")
    print()
    print(f"Total cases:       {len(human)}")
    print(f"Approved:          {counts['approve']}")
    print(f"Rejected:          {counts['reject']}")
    print(f"Investigate:       {counts['investigate']}")
    print(f"New v2 approvals:  {len(NEW_IDS)}")
    print()
    print("V2 human-review validation successful.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValidationError as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)

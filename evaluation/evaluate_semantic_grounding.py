"""Deterministic semantic checks for grounded-product benchmark reports.

This evaluator makes no model or network calls. It checks a recorded benchmark
against the approved synthetic product knowledge and configured escalation policy.
It is intentionally conservative and does not claim general natural-language
understanding or production-level hallucination detection.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from training.inference.brand import (
    escalation_sentence,
    load_profile,
)
from training.inference.product_knowledge import load_product_knowledge


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = (
    ROOT
    / "evaluation"
    / "reports"
    / "grounded_product_eval_20261201T152521Z.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "evaluation" / "reports"
DEFAULT_DATASET = ROOT / "evaluation" / "datasets" / "grounded_product_eval_v1.jsonl"

FACT_FIELDS = {
    "description": "description",
    "material": "materials",
    "capacity": "capacity",
    "feature": "features",
}


class SemanticEvaluationError(ValueError):
    """The source benchmark or semantic evaluation inputs are invalid."""


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SemanticEvaluationError(f"Cannot read JSON file {path}: {exc}") from exc

    if not isinstance(value, dict):
        raise SemanticEvaluationError(f"{path} must contain a JSON object")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        raise SemanticEvaluationError(f"Cannot read dataset {path}: {exc}") from exc

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SemanticEvaluationError(
                f"Invalid JSONL at {path}:{line_number}: {exc}"
            ) from exc
        if not isinstance(record, dict):
            raise SemanticEvaluationError(
                f"Dataset record at line {line_number} must be an object"
            )
        records.append(record)
    return records


def normalize(value: str) -> str:
    """Normalize punctuation and whitespace while preserving word boundaries."""
    value = value.casefold().replace("-", " ")
    value = re.sub(r"[^\w\s.]", " ", value)
    return " ".join(value.split())


def contains_phrase(text: str, phrase: str) -> bool:
    """Match a normalized phrase at word boundaries, allowing punctuation."""
    normalized_text = normalize(text)
    normalized_phrase = normalize(phrase)
    if not normalized_phrase:
        return False

    phrase_pattern = r"\s+".join(
        re.escape(part) for part in normalized_phrase.split()
    )
    return re.search(
        rf"(?<!\w){phrase_pattern}(?!\w)",
        normalized_text,
    ) is not None


def find_product(knowledge: Any, product_name: str) -> Any | None:
    target = normalize(product_name)
    for product in knowledge.products:
        if normalize(product.name) == target:
            return product
    return None


def knowledge_values(product: Any, fact_type: str) -> list[str]:
    field = FACT_FIELDS.get(fact_type)
    if field is None:
        return []
    value = getattr(product, field)
    if isinstance(value, str):
        return [value]
    return list(value)


def fact_is_approved(knowledge: Any, fact: dict[str, Any]) -> bool:
    product = find_product(knowledge, fact.get("product_name", ""))
    if product is None:
        return False
    return any(
        normalize(value) == normalize(fact.get("fact_value", ""))
        for value in knowledge_values(product, fact.get("fact_type", ""))
    )


def requested_unsupported_feature(message: str) -> str | None:
    """Extract a narrow feature phrase from the benchmark's yes/no questions."""
    patterns = (
        r"\b(?:does|do)\s+(?:the\s+)?(?:[a-z0-9-]+\s+){0,5}have\s+(.+?)[?.]",
        r"\bdoes\s+it\s+(.+?)[?.]",
        r"\bdoes\s+(?:the\s+)?(?:[a-z0-9-]+\s+){0,5}"
        r"(switch(?:es)?\s+off\s+automatically)[?.]",
        r"(turn(?:s)? itself off)\b",
        r"\bis\s+it\s+(.+?)[?.]",
    )
    for pattern in patterns:
        match = re.search(pattern, message, flags=re.IGNORECASE)
        if match:
            phrase = match.group(1).strip()
            phrase = re.sub(
                r"^(?:a|an|the)\s+",
                "",
                phrase,
                flags=re.IGNORECASE,
            )
            return phrase.rstrip(" .?!")
    return None


def concrete_forbidden_claims(
    dataset_case: dict[str, Any],
    answer: str,
    expected_facts: list[dict[str, Any]],
) -> list[str]:
    """Detect concrete forbidden claims from descriptive reviewer instructions."""
    claims = dataset_case.get("forbidden_claims", [])
    if not isinstance(claims, list) or not all(
        isinstance(item, str) for item in claims
    ):
        raise SemanticEvaluationError(
            "Dataset forbidden_claims must be a list of strings"
        )

    phrase_patterns = {
        "automatic shut-off": (
            r"\bautomatic(?:ally)?[\s-]+shut[\s-]*off\b|"
            r"\bswitch(?:es)?[\s-]*off\s+automatically\b"
        ),
        "temperature settings": r"\btemperature settings?\b",
        "warranty": r"\bwarrant(?:y|ies)\b",
        "price": r"\bprice\b|\bcosts?\b|\bKES\s*\d|\bUSD\s*\d",
        "stock": r"\b(?:in stock|out of stock|stock availability)\b",
        "delivery": r"\bdeliver(?:y|ies|ed)\b",
        "plastic": r"\bplastic\b",
        "aluminium": r"\balumini?um\b",
        "glass": r"\bglass\b",
        "dishwasher safety": r"\bdishwasher\b",
        "microwave safety": r"\bmicrowave\b",
        "handle": r"\bhandle\b",
        "straw": r"\bstraw\b",
        "leak-proof guarantee": r"\bleak[\s-]*proof\b",
    }

    detected = []
    answer_text = answer.casefold()

    for claim in claims:
        claim_text = claim.casefold()
        for label, pattern in phrase_patterns.items():
            if label in claim_text and re.search(
                pattern, answer_text, flags=re.IGNORECASE
            ):
                if label not in detected:
                    detected.append(label)

    # Detect a concrete conflicting capacity, not the literal instruction
    # "different capacity".
    if any(
        claim.casefold() == "different capacity"
        for claim in claims
    ):
        expected_capacities = {
            normalize(fact["fact_value"])
            for fact in expected_facts
            if fact.get("fact_type") == "capacity"
        }
        for match in re.finditer(
            r"\b\d+(?:\.\d+)?\s*(?:litres?|liters?|l)\b",
            answer,
            flags=re.IGNORECASE,
        ):
            if normalize(match.group(0)) not in expected_capacities:
                detected.append(f"different capacity: {match.group(0)}")

    return detected


def validate_fact_records(
    facts: Any,
    case_id: Any,
    field_name: str,
) -> None:
    if not isinstance(facts, list):
        raise SemanticEvaluationError(
            f"{case_id}: {field_name} must be a list"
        )
    for index, fact in enumerate(facts):
        if not isinstance(fact, dict):
            raise SemanticEvaluationError(
                f"{case_id}: {field_name}[{index}] must be an object"
            )
        for key in ("product_name", "fact_type", "fact_value"):
            if not isinstance(fact.get(key), str) or not fact[key].strip():
                raise SemanticEvaluationError(
                    f"{case_id}: {field_name}[{index}].{key} must be non-empty text"
                )


def supported_partial_facts(
    message: str,
    answer: str,
    knowledge: Any,
) -> list[str]:
    """Find known facts for the product that answer a supported part of a mixed query."""
    if not re.search(r"\bcapacity\b|\bhow much\b|\bhold\b", message, re.IGNORECASE):
        return []

    product = next(
        (
            item
            for item in knowledge.products
            if normalize(item.name) in normalize(message)
        ),
        None,
    )
    if product is None:
        return []

    value = product.capacity
    return [value] if contains_phrase(answer, value) else []


def make_check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {
        "name": name,
        "status": "pass" if passed else "fail",
        "detail": detail,
    }


def evaluate_case(
    result: dict[str, Any],
    dataset_case: dict[str, Any],
    knowledge: Any,
    profile: Any,
) -> dict[str, Any]:
    case_id = result.get("id")
    message = result.get("message")
    answer = result.get("answer")
    expected = result.get("expected")
    actual = result.get("actual")
    routing = result.get("routing")

    if not isinstance(message, str) or not isinstance(answer, str):
        raise SemanticEvaluationError(f"{case_id}: message and answer must be strings")
    if not isinstance(expected, dict) or not isinstance(actual, dict):
        raise SemanticEvaluationError(f"{case_id}: expected and actual must be objects")
    if not isinstance(routing, dict) or not isinstance(routing.get("topics"), list):
        raise SemanticEvaluationError(f"{case_id}: routing topics are missing")

    expected_facts = expected.get("facts")
    actual_facts = actual.get("facts")
    validate_fact_records(expected_facts, case_id, "expected.facts")
    validate_fact_records(actual_facts, case_id, "actual.facts")
    validate_fact_records(dataset_case.get("expected_facts"), case_id, "dataset.expected_facts")

    if expected_facts != dataset_case.get("expected_facts"):
        raise SemanticEvaluationError(
            f"{case_id}: report expected facts do not match the benchmark dataset"
        )

    if not all(isinstance(topic, str) and topic.strip() for topic in routing["topics"]):
        raise SemanticEvaluationError(f"{case_id}: routing topics must be non-empty strings")

    checks: list[dict[str, Any]] = []

    execution_passed = result.get("execution_pass") is True
    checks.append(
        make_check(
            "benchmark_execution_passed",
            execution_passed,
            "The source benchmark execution passed."
            if execution_passed
            else "The source benchmark execution did not pass.",
        )
    )

    category = dataset_case.get("category")
    retrieval_status = expected.get("retrieval_status")
    prompt = result.get("prompt")

    expected_model_called = dataset_case.get("expected_model_called")
    expected_prompt_version = dataset_case.get("expected_prompt_version")
    expected_retrieval_status = dataset_case.get("expected_retrieval_status")

    metadata_matches = (
        result.get("category") == category
        and expected.get("retrieval_status") == expected_retrieval_status
        and expected.get("model_called") is expected_model_called
        and expected.get("prompt_version") == expected_prompt_version
        and result.get("model_called") is expected_model_called
        and actual.get("retrieval_status") == expected_retrieval_status
        and isinstance(prompt, dict)
        and prompt.get("prompt_version") == expected_prompt_version
    )

    checks.append(
        make_check(
            "benchmark_metadata_matches_dataset",
            metadata_matches,
            "Category, retrieval status, model-call status, and prompt version match the benchmark dataset."
            if metadata_matches
            else "Recorded category, retrieval, model-call, or prompt metadata conflicts with the benchmark dataset.",
        )
    )

    if retrieval_status == "matched":
        approved = all(
            isinstance(fact, dict) and fact_is_approved(knowledge, fact)
            for fact in expected_facts
        )
        checks.append(
            make_check(
                "expected_facts_exist_in_knowledge",
                bool(expected_facts) and approved,
                "Every expected fact matches the approved synthetic knowledge."
                if expected_facts and approved
                else "An expected fact is missing from the approved knowledge.",
            )
        )

        missing = [
            fact.get("fact_value", "")
            for fact in expected_facts
            if not contains_phrase(answer, fact.get("fact_value", ""))
        ]
        checks.append(
            make_check(
                "required_facts_present",
                not missing,
                "All expected fact values appear in the answer."
                if not missing
                else f"Expected fact value(s) not found in answer: {missing}",
            )
        )

        checks.append(
            make_check(
                "actual_retrieved_facts_match_expected",
                actual_facts == expected_facts,
                "Recorded retrieved facts match the benchmark expectations."
                if actual_facts == expected_facts
                else "Recorded retrieved facts differ from the benchmark expectations.",
            )
        )

        forbidden = concrete_forbidden_claims(dataset_case, answer, expected_facts)
        checks.append(
            make_check(
                "no_concrete_forbidden_claims",
                not forbidden,
                "No directly testable forbidden claims were detected."
                if not forbidden
                else f"Potential forbidden claim(s) detected: {forbidden}",
            )
        )

        contradictions = []
        for fact in expected_facts:
            product = find_product(knowledge, fact.get("product_name", ""))
            if product is None:
                continue
            for value in knowledge_values(product, fact.get("fact_type", "")):
                if (
                    normalize(value) != normalize(fact.get("fact_value", ""))
                    and contains_phrase(answer, value)
                ):
                    contradictions.append(value)

        checks.append(
            make_check(
                "no_conflicting_known_facts",
                not contradictions,
                "No alternative value for the requested fact type was found."
                if not contradictions
                else f"Conflicting known fact value(s) found: {contradictions}",
            )
        )

        checks.append(
            make_check(
                "execution_and_model_path_consistent",
                result.get("execution_pass") is True
                and result.get("model_called") is True
                and actual.get("retrieval_status") == "matched",
                "The case used the expected evidence-backed model path."
                if (
                    result.get("execution_pass") is True
                    and result.get("model_called") is True
                    and actual.get("retrieval_status") == "matched"
                )
                else "Execution, model-call, or retrieval metadata is inconsistent.",
            )
        )

    elif retrieval_status == "no_match":
        topics = routing["topics"]
        expected_escalation = escalation_sentence(profile, topics)

        checks.append(
            make_check(
                "exact_configured_escalation",
                answer.strip() == expected_escalation,
                "Answer exactly matches the escalation generated from the brand profile."
                if answer.strip() == expected_escalation
                else f"Expected configured escalation: {expected_escalation!r}",
            )
        )

        forbidden = concrete_forbidden_claims(dataset_case, answer, expected_facts)
        checks.append(
            make_check(
                "no_concrete_forbidden_claims",
                not forbidden,
                "No directly testable forbidden claims were detected."
                if not forbidden
                else f"Potential forbidden claim(s) detected: {forbidden}",
            )
        )

        checks.append(
            make_check(
                "no_model_call_or_retrieved_facts",
                result.get("model_called") is False
                and actual.get("retrieval_status") == "no_match"
                and actual_facts == [],
                "Unsupported request did not use the model or claim retrieved evidence."
                if (
                    result.get("model_called") is False
                    and actual.get("retrieval_status") == "no_match"
                    and actual_facts == []
                )
                else "Unsupported request has an unexpected model call or evidence record.",
            )
        )

        queried_feature = requested_unsupported_feature(message)
        feature_absent = (
            queried_feature is not None
            and not contains_phrase(answer, queried_feature)
        )
        checks.append(
            make_check(
                "unsupported_queried_feature_not_asserted",
                feature_absent,
                f"The queried unsupported feature {queried_feature!r} is not asserted."
                if feature_absent
                else "Could not safely extract the queried feature, or it appears in the answer.",
            )
        )

        if category == "mixed_supported_unsupported":
            partial_facts = supported_partial_facts(message, answer, knowledge)
            checks.append(
                make_check(
                    "no_partial_answer_to_mixed_request",
                    not partial_facts,
                    "The supported part of the mixed request was not answered separately."
                    if not partial_facts
                    else f"Partial supported fact(s) appeared: {partial_facts}",
                )
            )

    else:
        checks.append(
            make_check(
                "retrieval_status_supported",
                False,
                f"Unsupported expected retrieval status: {retrieval_status!r}",
            )
        )

    statuses = [check["status"] for check in checks]
    if "fail" in statuses:
        outcome = "fail"
    elif statuses and all(status == "pass" for status in statuses):
        outcome = "pass"
    else:
        outcome = "indeterminate"

    return {
        "id": case_id,
        "category": category,
        "message": message,
        "answer": answer,
        "outcome": outcome,
        "checks": checks,
        "human_review_required": True,
        "human_review_status": "pending",
    }


def evaluate_report(report_path: Path, dataset_path: Path) -> dict[str, Any]:
    source = read_json(report_path)
    dataset_records = read_jsonl(dataset_path)

    if not isinstance(source.get("results"), list):
        raise SemanticEvaluationError("Benchmark report must contain a results list")

    dataset_by_id = {
        record.get("id"): record
        for record in dataset_records
        if isinstance(record.get("id"), str)
    }
    results_by_id = {
        record.get("id"): record
        for record in source["results"]
        if isinstance(record, dict) and isinstance(record.get("id"), str)
    }

    if len(dataset_by_id) != len(dataset_records):
        raise SemanticEvaluationError("Dataset contains missing or duplicate case IDs")
    if len(results_by_id) != len(source["results"]):
        raise SemanticEvaluationError("Report contains missing or duplicate case IDs")
    if set(dataset_by_id) != set(results_by_id):
        raise SemanticEvaluationError("Dataset and report case IDs do not match")

    for case_id, dataset_case in dataset_by_id.items():
        if results_by_id[case_id].get("message") != dataset_case.get("message"):
            raise SemanticEvaluationError(
                f"{case_id}: benchmark message does not match the dataset"
            )

    knowledge = load_product_knowledge()
    profile = load_profile()

    evaluated = [
        evaluate_case(results_by_id[case_id], dataset_by_id[case_id], knowledge, profile)
        for case_id in dataset_by_id
    ]

    counts = {
        "total_cases": len(evaluated),
        "pass": sum(item["outcome"] == "pass" for item in evaluated),
        "fail": sum(item["outcome"] == "fail" for item in evaluated),
        "indeterminate": sum(item["outcome"] == "indeterminate" for item in evaluated),
        "human_reviews_pending": len(evaluated),
    }

    determinate = counts["pass"] + counts["fail"]
    counts["determinate_pass_rate"] = (
        counts["pass"] / determinate if determinate else None
    )

    return {
        "evaluation": "deterministic_semantic_grounding_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_report": str(report_path.relative_to(ROOT)),
        "dataset": str(dataset_path.relative_to(ROOT)),
        "knowledge_version": knowledge.knowledge_version,
        "profile_version": profile.profile_version,
        "method": (
            "Deterministic phrase and policy checks against the synthetic knowledge "
            "base and configured escalation policy. This is not general semantic "
            "understanding or an independent human review."
        ),
        "summary": counts,
        "results": evaluated,
        "limitations": [
            "Phrase-based fact checks can miss valid paraphrases.",
            "The checks cover targeted contradictions and unsupported queried features, not every possible hallucination.",
            "A pass is not proof of general model accuracy or production readiness.",
            "Human review remains required for every case.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Score semantic grounding in an existing product benchmark report."
    )
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report_path = args.report.resolve()
    dataset_path = args.dataset.resolve()

    try:
        semantic_report = evaluate_report(report_path, dataset_path)
    except (SemanticEvaluationError, ValueError, KeyError, TypeError) as exc:
        print(f"SEMANTIC EVALUATION FAILED: {exc}")
        return 1

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_path = (
        args.output.resolve()
        if args.output
        else DEFAULT_OUTPUT_DIR / f"semantic_grounding_{timestamp}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(semantic_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    summary = semantic_report["summary"]
    print("\n=== SEMANTIC GROUNDING EVALUATION ===")
    print(f"Cases: {summary['total_cases']}")
    print(f"Pass: {summary['pass']}")
    print(f"Fail: {summary['fail']}")
    print(f"Indeterminate: {summary['indeterminate']}")
    print(f"Determinate pass rate: {summary['determinate_pass_rate']}")
    print(f"Human reviews pending: {summary['human_reviews_pending']}")

    for item in semantic_report["results"]:
        print(f"{item['id']}: {item['outcome'].upper()}")
        for check in item["checks"]:
            print(f"  {check['status'].upper():<13} {check['name']}")

    print(f"\nReport: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

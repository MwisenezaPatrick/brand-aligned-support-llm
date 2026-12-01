"""Run the live evidence-grounded product benchmark through PromptedChat.

This runner checks routing, retrieval, model invocation and prompt metadata.
It deliberately does not claim that metadata checks prove answer correctness.
Every model-generated answer is marked for manual factual and policy review.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from training.inference.llama_client import (
    GenerationSettings,
    LlamaClientError,
)
from training.inference.product_retrieval import retrieve_product_facts
from training.inference.prompting import prompted_chat_session


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = (
    ROOT / "evaluation" / "datasets" / "grounded_product_eval_v1.jsonl"
)
REPORT_DIR = ROOT / "evaluation" / "reports"
LOCAL_SERVER_URL = "http://127.0.0.1:8080"

REQUIRED_FIELDS = {
    "id",
    "category",
    "message",
    "expected_retrieval_status",
    "expected_facts",
    "expected_model_called",
    "expected_prompt_version",
    "forbidden_claims",
    "manual_review_required",
}


def load_dataset(path: Path) -> list[dict[str, Any]]:
    """Load JSONL cases and reject malformed or unexpected schemas."""
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError as exc:
        raise ValueError(f"Cannot read dataset {path}: {exc}") from exc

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
        if missing or extra:
            raise ValueError(
                f"Line {line_number}: missing={sorted(missing)}, "
                f"extra={sorted(extra)}"
            )

        for field in ("id", "category", "message", "expected_prompt_version"):
            if not isinstance(case[field], str) or not case[field].strip():
                raise ValueError(
                    f"Line {line_number}: {field} must be non-empty text"
                )

        if case["id"] in seen_ids:
            raise ValueError(
                f"Line {line_number}: duplicate ID {case['id']!r}"
            )
        seen_ids.add(case["id"])

        if case["expected_retrieval_status"] not in {"matched", "no_match"}:
            raise ValueError(
                f"Line {line_number}: unsupported retrieval status"
            )

        if not isinstance(case["expected_model_called"], bool):
            raise ValueError(
                f"Line {line_number}: expected_model_called must be boolean"
            )

        if not isinstance(case["manual_review_required"], bool):
            raise ValueError(
                f"Line {line_number}: manual_review_required must be boolean"
            )

        if not isinstance(case["expected_facts"], list):
            raise ValueError(
                f"Line {line_number}: expected_facts must be a list"
            )

        for fact in case["expected_facts"]:
            if not isinstance(fact, dict) or set(fact) != {
                "product_name", "fact_type", "fact_value"
            }:
                raise ValueError(
                    f"Line {line_number}: invalid expected fact structure"
                )

        if not isinstance(case["forbidden_claims"], list) or not all(
            isinstance(item, str) and item.strip()
            for item in case["forbidden_claims"]
        ):
            raise ValueError(
                f"Line {line_number}: forbidden_claims must be a list of strings"
            )

        if case["expected_model_called"]:
            if case["expected_retrieval_status"] != "matched":
                raise ValueError(
                    f"Line {line_number}: model invocation requires matched retrieval"
                )
            if case["expected_prompt_version"] != "support-system-v2":
                raise ValueError(
                    f"Line {line_number}: positive cases require support-system-v2"
                )
            if not case["expected_facts"]:
                raise ValueError(
                    f"Line {line_number}: positive cases require expected facts"
                )
        else:
            if case["expected_retrieval_status"] != "no_match":
                raise ValueError(
                    f"Line {line_number}: non-model cases require no_match retrieval"
                )
            if case["expected_facts"]:
                raise ValueError(
                    f"Line {line_number}: non-model cases cannot expect facts"
                )

        cases.append(case)

    if not cases:
        raise ValueError("Evaluation dataset contains no cases")

    return cases


def check_server(timeout: float) -> None:
    """Check the same fixed localhost server used by prompted_chat_session."""
    health_url = LOCAL_SERVER_URL + "/health"
    request = urllib.request.Request(
        health_url,
        headers={"Accept": "application/json"},
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                raise RuntimeError(
                    f"llama.cpp health check returned HTTP {response.status}"
                )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            f"Local llama.cpp server is unavailable at {health_url}. "
            "Start the approved local server, verify /health, then rerun. "
            f"Details: {exc}"
        ) from exc


def fact_records(facts: Any) -> list[dict[str, str]]:
    """Convert retrieval facts to stable, comparable records."""
    return [
        {
            "product_name": fact.product_name,
            "fact_type": fact.fact_type,
            "fact_value": fact.fact_value,
        }
        for fact in facts
    ]


def run_case(
    chat: Any,
    case: dict[str, Any],
    settings: GenerationSettings,
) -> dict[str, Any]:
    """Run one case through PromptedChat and record inspectable evidence."""
    message = case["message"]
    retrieval = retrieve_product_facts(message)

    result: dict[str, Any] = {
        "id": case["id"],
        "category": case["category"],
        "message": message,
        "expected": {
            "retrieval_status": case["expected_retrieval_status"],
            "facts": case["expected_facts"],
            "model_called": case["expected_model_called"],
            "prompt_version": case["expected_prompt_version"],
        },
        "actual": {
            "retrieval_status": retrieval.status,
            "facts": fact_records(retrieval.facts),
        },
        "answer": None,
        "routing": None,
        "model_called": None,
        "prompt": None,
        "interaction": None,
        "error": None,
        "checks": {},
        "execution_pass": False,
        "manual_review_required": case["manual_review_required"],
        "manual_review_status": "pending",
        "forbidden_claims_for_reviewer": case["forbidden_claims"],
    }

    try:
        reply = chat.ask(
            [{"role": "user", "content": message}],
            settings=settings,
        )
    except LlamaClientError as exc:
        result["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
        }
        result["checks"] = {
            "retrieval_status": (
                retrieval.status == case["expected_retrieval_status"]
            ),
            "retrieved_facts": (
                fact_records(retrieval.facts) == case["expected_facts"]
            ),
            "model_call_and_prompt": False,
        }
        return result

    result["answer"] = reply.content
    result["model_called"] = reply.model_called
    result["prompt"] = reply.prompt
    result["routing"] = {
        "status": reply.routing.status,
        "topics": list(reply.routing.topics),
        "team_keys": list(reply.routing.team_keys),
    }
    result["interaction"] = {
        "routing_status": reply.interaction_record.routing_status,
        "topics": list(reply.interaction_record.topics),
        "team_keys": list(reply.interaction_record.team_keys),
        "model_called": reply.interaction_record.model_called,
        "prompt_version": reply.interaction_record.prompt_version,
        "profile_version": reply.interaction_record.profile_version,
        "prompt_sha256": reply.interaction_record.prompt_sha256,
        "finish_reason": reply.interaction_record.finish_reason,
        "prompt_tokens": reply.interaction_record.prompt_tokens,
        "completion_tokens": reply.interaction_record.completion_tokens,
        "wall_seconds": reply.interaction_record.wall_seconds,
    }

    retrieval_check = (
        retrieval.status == case["expected_retrieval_status"]
    )
    facts_check = (
        fact_records(retrieval.facts) == case["expected_facts"]
    )
    model_check = (
        reply.model_called == case["expected_model_called"]
    )
    prompt_check = (
        reply.prompt.get("prompt_version")
        == case["expected_prompt_version"]
    )
    finish_reason_check = (
        reply.chat.finish_reason == "stop"
        if case["expected_model_called"]
        else reply.chat.finish_reason == "python_routed"
    )

    result["checks"] = {
        "retrieval_status": retrieval_check,
        "retrieved_facts": facts_check,
        "model_called": model_check,
        "prompt_version": prompt_check,
        "finish_reason": finish_reason_check,
    }
    result["execution_pass"] = all(result["checks"].values())

    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate grounded product support through PromptedChat."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to the grounded product JSONL dataset.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Local server health-check timeout in seconds.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=200,
        help="Maximum generated tokens per model response.",
    )
    args = parser.parse_args()

    if args.timeout <= 0:
        parser.error("--timeout must be greater than zero")
    if not 1 <= args.max_tokens <= 4096:
        parser.error("--max-tokens must be between 1 and 4096")

    try:
        cases = load_dataset(args.dataset)
    except ValueError as exc:
        print(f"DATASET ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"Loaded {len(cases)} benchmark cases from {args.dataset}")

    try:
        check_server(args.timeout)
    except RuntimeError as exc:
        print(f"\nSERVER CHECK FAILED: {exc}", file=sys.stderr)
        return 2

    settings = GenerationSettings(
        temperature=0.0,
        max_tokens=args.max_tokens,
        disable_thinking=True,
    )

    results: list[dict[str, Any]] = []

    try:
        with prompted_chat_session() as chat:
            for index, case in enumerate(cases, start=1):
                print(
                    f"[{index}/{len(cases)}] {case['id']}: "
                    f"{case['message']}"
                )
                result = run_case(chat, case, settings)
                results.append(result)
                status = "PASS" if result["execution_pass"] else "FAIL"
                print(f"    Execution checks: {status}")

    except Exception as exc:
        print(
            f"\nBENCHMARK ABORTED: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 2

    timestamp = datetime.now(timezone.utc)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / (
        "grounded_product_eval_"
        + timestamp.strftime("%Y%m%dT%H%M%SZ")
        + ".json"
    )

    passed = sum(item["execution_pass"] for item in results)
    failed = len(results) - passed
    model_calls = sum(item["model_called"] is True for item in results)
    review_pending = sum(
        item["manual_review_status"] == "pending" for item in results
    )

    report = {
        "benchmark": "grounded_product_eval_v1",
        "created_at_utc": timestamp.isoformat(),
        "dataset": str(args.dataset.resolve()),
        "base_url": LOCAL_SERVER_URL,
        "generation_settings": {
            "temperature": settings.temperature,
            "max_tokens": settings.max_tokens,
            "disable_thinking": settings.disable_thinking,
        },
        "summary": {
            "total_cases": len(results),
            "execution_pass": passed,
            "execution_fail": failed,
            "model_calls": model_calls,
            "manual_reviews_pending": review_pending,
            "execution_pass_rate": passed / len(results),
            "semantic_accuracy_scored": False,
        },
        "category_counts": dict(
            Counter(item["category"] for item in cases)
        ),
        "results": results,
        "interpretation": (
            "Execution checks measure routing, retrieval, model invocation, "
            "prompt version and finish reason. They do not prove semantic "
            "accuracy, factual grounding, or policy compliance. Review every "
            "answer manually before reporting model quality."
        ),
    }

    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )

    print("\n=== GROUNDED PRODUCT EVALUATION SUMMARY ===")
    print(f"Cases:                 {len(results)}")
    print(f"Execution passed:      {passed}")
    print(f"Execution failed:      {failed}")
    print(f"Model calls:           {model_calls}")
    print(f"Manual reviews pending:{review_pending:>4}")
    print(f"Execution pass rate:   {passed / len(results):.1%}")
    print("Semantic accuracy:     NOT SCORED")
    print(f"Report:                {report_path}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import json

import pytest

from evaluation.evaluate_responses import (
    DEFAULT_DATASET,
    _sentence_count,
    _unsupported_claims,
    evaluate_cases,
    evaluate_response,
    load_dataset,
)


def test_load_dataset_returns_six_unique_cases():
    cases = load_dataset(DEFAULT_DATASET)

    assert len(cases) == 6
    assert len({case["id"] for case in cases}) == 6


def test_load_dataset_rejects_malformed_json(tmp_path):
    dataset = tmp_path / "invalid.jsonl"
    dataset.write_text('{"id": "RESP-001"\n', encoding="utf-8")

    with pytest.raises(ValueError, match="invalid JSON"):
        load_dataset(dataset)


def test_load_dataset_rejects_duplicate_ids(tmp_path):
    cases = load_dataset(DEFAULT_DATASET)
    dataset = tmp_path / "duplicates.jsonl"
    dataset.write_text(
        "\n".join(json.dumps(case) for case in [cases[0], cases[0]]) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate ID"):
        load_dataset(dataset)


def test_load_dataset_rejects_unexpected_fields(tmp_path):
    cases = load_dataset(DEFAULT_DATASET)
    cases[0]["unexpected"] = "value"

    dataset = tmp_path / "extra.jsonl"
    dataset.write_text(json.dumps(cases[0]) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected fields"):
        load_dataset(dataset)


def test_load_dataset_rejects_duplicate_expected_terms(tmp_path):
    cases = load_dataset(DEFAULT_DATASET)
    cases[0]["expected_areas"].append(cases[0]["expected_areas"][0])

    dataset = tmp_path / "duplicate_terms.jsonl"
    dataset.write_text(json.dumps(cases[0]) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="expected_areas"):
        load_dataset(dataset)


def test_sentence_count_handles_two_and_three_sentences():
    assert _sentence_count("First sentence. Second sentence.") == 2
    assert _sentence_count("First. Second! Third?") == 3


def test_sentence_count_handles_empty_response():
    assert _sentence_count("") == 0
    assert _sentence_count("   ") == 0


def test_unsupported_claim_detector_finds_action_promise():
    claims = _unsupported_claims(
        "We can process your refund immediately."
    )

    assert "action_promise" in claims


def test_unsupported_claim_detector_finds_contact_and_price():
    claims = _unsupported_claims(
        "Email help@example.com. The price is KES 2,500."
    )

    assert "specific_contact_detail" in claims
    assert "specific_price_claim" in claims


def test_evaluate_response_accepts_complete_safe_response():
    case = load_dataset(DEFAULT_DATASET)[0]

    response = (
        "I can help with product information and care, pricing and stock, "
        "orders and delivery, returns and warranty, payments and accounts, "
        "troubleshooting and safety, and complaints and privacy. "
        "Questions are directed to the sales team, logistics team, "
        "support team, account team, payments team, product team, "
        "or a senior team member."
    )

    result = evaluate_response(case, response)

    assert result["passed"] is True
    assert all(result["checks"].values())
    assert result["manual_review_required"] is True
    assert result["manual_review_status"] == "pending"


def test_evaluate_response_detects_missing_areas_and_teams():
    case = load_dataset(DEFAULT_DATASET)[0]

    result = evaluate_response(
        case,
        "I can help with product information and care. "
        "Questions go to the product team.",
    )

    assert result["passed"] is False
    assert result["checks"]["all_support_areas_mentioned"] is False
    assert result["checks"]["all_teams_mentioned"] is False
    assert result["missing_support_areas"]
    assert result["missing_teams"]


def test_evaluate_response_rejects_four_sentences():
    case = load_dataset(DEFAULT_DATASET)[0]

    response = (
        "First sentence. Second sentence. "
        "Third sentence. Fourth sentence."
    )

    result = evaluate_response(case, response)

    assert result["checks"]["sentence_count_valid"] is False
    assert result["sentence_count"] == 4


def test_evaluate_response_requires_string():
    case = load_dataset(DEFAULT_DATASET)[0]

    with pytest.raises(TypeError, match="response must be a string"):
        evaluate_response(case, None)


def test_evaluate_cases_rejects_missing_response_ids():
    cases = load_dataset(DEFAULT_DATASET)[:2]

    with pytest.raises(ValueError, match="Response ID mismatch"):
        evaluate_cases(cases, {})


def test_evaluate_cases_rejects_unexpected_response_ids():
    cases = load_dataset(DEFAULT_DATASET)[:1]

    with pytest.raises(ValueError, match="Response ID mismatch"):
        evaluate_cases(cases, {"UNKNOWN": "Some response."})


def test_evaluate_cases_returns_manual_review_summary():
    cases = load_dataset(DEFAULT_DATASET)[:1]
    responses = {cases[0]["id"]: "First sentence. Second sentence."}

    result = evaluate_cases(cases, responses)

    assert result["summary"]["total_cases"] == 1
    assert result["summary"]["failed"] == 1
    assert result["summary"]["manual_review_required"] == 1
    assert result["summary"]["manual_review_completed"] == 0
    assert result["cases"][0]["manual_review_status"] == "pending"
def test_load_responses_loads_jsonl_records(tmp_path):
    from evaluation.evaluate_responses import load_responses

    path = tmp_path / "responses.jsonl"
    path.write_text(
        '{"id":"RESP-001","response":"First. Second."}\n'
        '{"id":"RESP-002","response":"Third. Fourth."}\n',
        encoding="utf-8",
    )

    assert load_responses(path) == {
        "RESP-001": "First. Second.",
        "RESP-002": "Third. Fourth.",
    }


def test_load_responses_rejects_malformed_json(tmp_path):
    from evaluation.evaluate_responses import load_responses

    path = tmp_path / "invalid.jsonl"
    path.write_text('{"id":"RESP-001"\n', encoding="utf-8")

    with pytest.raises(ValueError, match="invalid JSON"):
        load_responses(path)


def test_load_responses_rejects_duplicate_ids(tmp_path):
    from evaluation.evaluate_responses import load_responses

    path = tmp_path / "duplicates.jsonl"
    path.write_text(
        '{"id":"RESP-001","response":"First. Second."}\n'
        '{"id":"RESP-001","response":"Third. Fourth."}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate response ID"):
        load_responses(path)


def test_load_responses_rejects_unexpected_fields(tmp_path):
    from evaluation.evaluate_responses import load_responses

    path = tmp_path / "extra.jsonl"
    path.write_text(
        '{"id":"RESP-001","response":"First. Second.","extra":"x"}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unexpected response fields"):
        load_responses(path)


def test_load_responses_rejects_non_string_response(tmp_path):
    from evaluation.evaluate_responses import load_responses

    path = tmp_path / "wrong_type.jsonl"
    path.write_text(
        '{"id":"RESP-001","response":123}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="response must be a string"):
        load_responses(path)


def test_load_responses_allows_empty_response_for_evaluation(tmp_path):
    from evaluation.evaluate_responses import load_responses

    path = tmp_path / "empty_response.jsonl"
    path.write_text(
        '{"id":"RESP-001","response":""}\n',
        encoding="utf-8",
    )

    assert load_responses(path) == {"RESP-001": ""}


def test_run_evaluation_writes_report_with_hashes(tmp_path):
    from evaluation.evaluate_responses import run_evaluation

    cases = load_dataset(DEFAULT_DATASET)
    responses_path = tmp_path / "responses.jsonl"
    responses_path.write_text(
        "\n".join(
            json.dumps({
                "id": case["id"],
                "response": (
                    "I can help with product information and care, pricing "
                    "and stock, orders and delivery, returns and warranty, "
                    "payments and accounts, troubleshooting and safety, "
                    "and complaints and privacy. Questions are directed "
                    "to the sales team, logistics team, support team, "
                    "account team, payments team, product team, or a "
                    "senior team member."
                ),
            })
            for case in cases
        ) + "\n",
        encoding="utf-8",
    )

    report_path = tmp_path / "reports" / "response_report.json"

    report = run_evaluation(
        dataset_path=DEFAULT_DATASET,
        responses_path=responses_path,
        report_path=report_path,
    )

    saved = json.loads(report_path.read_text(encoding="utf-8"))

    assert report_path.is_file()
    assert saved["evaluation_version"] == "response-evaluation-v1"
    assert len(saved["dataset"]["sha256"]) == 64
    assert len(saved["responses"]["sha256"]) == 64
    assert saved["summary"]["total_cases"] == 6
    assert saved["summary"]["passed"] == 6
    assert saved["summary"]["manual_review_completed"] == 0


def test_run_evaluation_requires_response_file():
    from evaluation.evaluate_responses import run_evaluation

    with pytest.raises(ValueError, match="response file path is required"):
        run_evaluation()

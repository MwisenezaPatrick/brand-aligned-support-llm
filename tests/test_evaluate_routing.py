from __future__ import annotations

import json

import pytest

from evaluation.evaluate_routing import (
    DEFAULT_DATASET,
    _label_metrics,
    _status_metrics,
    evaluate_cases,
    load_dataset,
    run_evaluation,
)


def test_load_dataset_returns_all_40_cases():
    cases = load_dataset(DEFAULT_DATASET)
    assert len(cases) == 40
    assert len({case["id"] for case in cases}) == 40


def test_load_dataset_rejects_malformed_json(tmp_path):
    dataset = tmp_path / "invalid.jsonl"
    dataset.write_text('{"id": "CASE-001"\n', encoding="utf-8")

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



def test_load_dataset_accepts_deterministic_ordinary_case(tmp_path):
    cases = load_dataset(DEFAULT_DATASET)
    case = next(item for item in cases if item["id"] == "EVAL-038")
    case["expected_response_mode"] = "python_deterministic"

    dataset = tmp_path / "deterministic.jsonl"
    dataset.write_text(
        "\n".join(json.dumps(item) for item in cases) + "\n",
        encoding="utf-8",
    )

    loaded = load_dataset(dataset)

    deterministic = next(
        item for item in loaded if item["id"] == "EVAL-038"
    )
    assert deterministic["expected_status"] == "ordinary"
    assert deterministic["expected_response_mode"] == "python_deterministic"


def test_load_dataset_rejects_deterministic_mode_for_routed_case(tmp_path):
    cases = load_dataset(DEFAULT_DATASET)
    cases[0]["expected_response_mode"] = "python_deterministic"

    dataset = tmp_path / "invalid_response_mode.jsonl"
    dataset.write_text(
        "\n".join(json.dumps(item) for item in cases) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="response mode does not match status"):
        load_dataset(dataset)


def test_label_metrics_calculate_micro_scores():
    expected = [["refunds", "returns"], ["delivery"]]
    actual = [["refunds", "warranty"], ["delivery"]]

    metrics = _label_metrics(expected, actual)

    assert metrics["exact_match_rate"] == pytest.approx(0.5)
    assert metrics["micro_precision"] == pytest.approx(2 / 3)
    assert metrics["micro_recall"] == pytest.approx(2 / 3)
    assert metrics["micro_f1"] == pytest.approx(2 / 3)


def test_status_metrics_calculate_accuracy_and_confusion_matrix():
    expected = ["routed", "ambiguous", "ordinary", "routed"]
    actual = ["routed", "ordinary", "ordinary", "ambiguous"]

    metrics = _status_metrics(expected, actual)

    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["confusion_matrix"]["routed"]["routed"] == 1
    assert metrics["confusion_matrix"]["routed"]["ambiguous"] == 1
    assert metrics["confusion_matrix"]["ambiguous"]["ordinary"] == 1
    assert metrics["per_class"]["ordinary"]["recall"] == pytest.approx(1.0)


def test_evaluate_cases_detects_incorrect_prediction():
    from training.inference.brand import load_profile

    cases = load_dataset(DEFAULT_DATASET)[:1]
    cases[0] = {
        **cases[0],
        "expected_status": "ordinary",
        "expected_topics": [],
        "expected_team_keys": [],
        "expected_response_mode": "model_generated",
    }

    result = evaluate_cases(cases, load_profile())

    assert result["summary"]["total_cases"] == 1
    assert result["summary"]["failed"] == 1
    assert result["cases"][0]["passed"] is False
    assert result["cases"][0]["checks"]["status_match"] is False


def test_run_evaluation_writes_report_with_hashes(tmp_path):
    report_path = tmp_path / "routing_report.json"

    report = run_evaluation(
        dataset_path=DEFAULT_DATASET,
        report_path=report_path,
    )

    assert report_path.is_file()
    saved = json.loads(report_path.read_text(encoding="utf-8"))

    assert saved["evaluation_version"] == "routing-evaluation-v1"
    assert len(saved["dataset"]["sha256"]) == 64
    assert len(saved["profile"]["sha256"]) == 64
    assert saved["summary"]["total_cases"] == 40
    assert saved["summary"]["failed"] == 0
    assert report["summary"]["exact_case_accuracy"] == 1.0

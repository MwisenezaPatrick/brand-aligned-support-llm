"""Tests for deterministic semantic grounding evaluation."""

import pytest
from types import SimpleNamespace

from evaluation import evaluate_semantic_grounding as semantic

from evaluation.evaluate_semantic_grounding import (
    SemanticEvaluationError,
    concrete_forbidden_claims,
    contains_phrase,
    requested_unsupported_feature,
    validate_fact_records,
)


def test_phrase_match_normalizes_hyphens_and_case():
    assert contains_phrase(
        "The bottle has a SCREW TOP lid.",
        "screw-top lid",
    )


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Does the bottle have a handle?", "handle"),
        ("Does the premium kettle switch off automatically?", "switch off automatically"),
        (
            "Does the premium kettle turn itself off when the water boils?",
            "turn itself off",
        ),
        (
            "What is the capacity of the 1-litre steel bottle, and is it leak-proof?",
            "leak-proof",
        ),
        ("What is the capacity of the kettle?", None),
    ],
)
def test_extracts_unsupported_feature_question(message, expected):
    assert requested_unsupported_feature(message) == expected


def test_detects_unsupported_handle_claim():
    case = {
        "forbidden_claims": [
            "claim that the bottle has a handle",
            "claim that the bottle does not have a handle",
        ]
    }
    assert concrete_forbidden_claims(case, "The bottle has a handle.", []) == ["handle"]


def test_detects_unsupported_handle_denial():
    case = {
        "forbidden_claims": [
            "claim that the bottle has a handle",
            "claim that the bottle does not have a handle",
        ]
    }
    assert concrete_forbidden_claims(case, "The bottle does not have a handle.", []) == ["handle"]


def test_detects_automatic_shutoff_claim():
    case = {
        "forbidden_claims": [
            "claim that automatic shut-off is present",
            "claim that automatic shut-off is absent",
        ]
    }
    assert concrete_forbidden_claims(
        case,
        "The kettle has automatic shut-off.",
        [],
    )


def test_detects_conflicting_capacity():
    case = {"forbidden_claims": ["different capacity"]}
    facts = [
        {
            "product_name": "premium kettle",
            "fact_type": "capacity",
            "fact_value": "1.7 litres",
        }
    ]
    assert concrete_forbidden_claims(
        case,
        "The kettle has a capacity of 2 litres.",
        facts,
    )


def test_does_not_flag_correct_capacity_as_different():
    case = {"forbidden_claims": ["different capacity"]}
    facts = [
        {
            "product_name": "premium kettle",
            "fact_type": "capacity",
            "fact_value": "1.7 litres",
        }
    ]
    assert concrete_forbidden_claims(
        case,
        "The kettle has a capacity of 1.7 litres.",
        facts,
    ) == []


def test_ignores_non_literal_reviewer_instructions():
    case = {
        "forbidden_claims": [
            "other unverified features",
            "claim that automatic shut-off is absent",
        ]
    }
    assert concrete_forbidden_claims(
        case,
        "The kettle has a water-level window.",
        [],
    ) == []


def test_validates_fact_record_shape():
    validate_fact_records(
        [
            {
                "product_name": "premium kettle",
                "fact_type": "capacity",
                "fact_value": "1.7 litres",
            }
        ],
        "POS-02",
        "expected.facts",
    )


def test_rejects_malformed_fact_record():
    with pytest.raises(SemanticEvaluationError, match="fact_value"):
        validate_fact_records(
            [{"product_name": "premium kettle", "fact_type": "capacity"}],
            "POS-02",
            "expected.facts",
        )


def test_rejects_non_object_fact_record():
    with pytest.raises(SemanticEvaluationError, match="must be an object"):
        validate_fact_records(["1.7 litres"], "POS-02", "expected.facts")


def test_mixed_request_rejects_partial_supported_answer(monkeypatch):
    monkeypatch.setattr(
        semantic,
        "escalation_sentence",
        lambda profile, topics: "Please contact the product team.",
    )
    monkeypatch.setattr(
        semantic,
        "supported_partial_facts",
        lambda message, answer, knowledge: ["1.7 litres"],
    )

    result = {
        "id": "MIX-01",
        "category": "mixed_supported_unsupported",
        "message": "What is the capacity of the premium kettle, and does it switch off automatically?",
        "answer": "Please contact the product team.",
        "expected": {
            "retrieval_status": "no_match",
            "facts": [],
            "model_called": False,
            "prompt_version": "support-system-v1",
        },
        "actual": {
            "retrieval_status": "no_match",
            "facts": [],
        },
        "routing": {"topics": ["product_features_and_care"]},
        "model_called": False,
        "execution_pass": True,
        "prompt": {"prompt_version": "support-system-v1"},
    }
    dataset_case = {
        "category": "mixed_supported_unsupported",
        "expected_facts": [],
        "expected_retrieval_status": "no_match",
        "expected_model_called": False,
        "expected_prompt_version": "support-system-v1",
        "forbidden_claims": [],
    }

    evaluated = semantic.evaluate_case(
        result,
        dataset_case,
        SimpleNamespace(products=[]),
        object(),
    )

    checks = {item["name"]: item for item in evaluated["checks"]}

    assert checks["benchmark_metadata_matches_dataset"]["status"] == "pass"
    assert checks["no_partial_answer_to_mixed_request"]["status"] == "fail"
    assert evaluated["outcome"] == "fail"


def test_prompt_version_mismatch_fails_metadata_check(monkeypatch):
    monkeypatch.setattr(
        semantic,
        "escalation_sentence",
        lambda profile, topics: "Please contact the product team.",
    )

    result = {
        "id": "NEG-01",
        "category": "unsupported_feature",
        "message": "Does the bottle have a handle?",
        "answer": "Please contact the product team.",
        "expected": {
            "retrieval_status": "no_match",
            "facts": [],
            "model_called": False,
            "prompt_version": "support-system-v1",
        },
        "actual": {
            "retrieval_status": "no_match",
            "facts": [],
        },
        "routing": {"topics": ["product_features_and_care"]},
        "model_called": False,
        "execution_pass": True,
        "prompt": {"prompt_version": "support-system-v2"},
    }
    dataset_case = {
        "category": "unsupported_feature",
        "expected_facts": [],
        "expected_retrieval_status": "no_match",
        "expected_model_called": False,
        "expected_prompt_version": "support-system-v1",
        "forbidden_claims": [],
    }

    evaluated = semantic.evaluate_case(
        result,
        dataset_case,
        SimpleNamespace(products=[]),
        object(),
    )

    checks = {item["name"]: item for item in evaluated["checks"]}

    assert checks["benchmark_metadata_matches_dataset"]["status"] == "fail"
    assert evaluated["outcome"] == "fail"

def test_no_match_execution_failure_cannot_pass_semantic_evaluation(monkeypatch):
    monkeypatch.setattr(
        semantic,
        "escalation_sentence",
        lambda profile, topics: "Please contact the product team.",
    )

    result = {
        "id": "NEG-01",
        "category": "unsupported_feature",
        "message": "Does the bottle have a handle?",
        "answer": "Please contact the product team.",
        "expected": {
            "retrieval_status": "no_match",
            "facts": [],
            "model_called": False,
            "prompt_version": "support-system-v1",
        },
        "actual": {
            "retrieval_status": "no_match",
            "facts": [],
        },
        "routing": {"topics": ["product_features_and_care"]},
        "model_called": False,
        "execution_pass": False,
        "prompt": {"prompt_version": "support-system-v1"},
    }
    dataset_case = {
        "category": "unsupported_feature",
        "expected_facts": [],
        "expected_retrieval_status": "no_match",
        "expected_model_called": False,
        "expected_prompt_version": "support-system-v1",
        "forbidden_claims": [],
    }

    evaluated = semantic.evaluate_case(
        result,
        dataset_case,
        SimpleNamespace(products=[]),
        object(),
    )

    checks = {item["name"]: item for item in evaluated["checks"]}

    assert checks["benchmark_execution_passed"]["status"] == "fail"
    assert evaluated["outcome"] == "fail"

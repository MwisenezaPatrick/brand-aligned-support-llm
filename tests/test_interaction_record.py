"""Tests for privacy-conscious support interaction records."""

import json
from dataclasses import replace

import pytest

from training.inference.interaction_record import (
    SCHEMA_VERSION,
    InteractionRecord,
)


@pytest.fixture
def record():
    return InteractionRecord(
        routing_status="routed",
        topics=("refunds_and_returns",),
        team_keys=("customer_support",),
        model_called=False,
        prompt_version="support_v1",
        profile_version="1.0",
        prompt_sha256="a" * 64,
        finish_reason="python_routed",
        prompt_tokens=None,
        completion_tokens=None,
        wall_seconds=0.0,
    )


def test_record_captures_expected_metadata(record):
    data = record.to_dict()

    assert data["schema_version"] == SCHEMA_VERSION
    assert data["routing_status"] == "routed"
    assert data["topics"] == ["refunds_and_returns"]
    assert data["team_keys"] == ["customer_support"]
    assert data["model_called"] is False
    assert data["finish_reason"] == "python_routed"
    assert data["prompt_tokens"] is None
    assert data["completion_tokens"] is None


@pytest.mark.parametrize("status", ["routed", "ambiguous", "ordinary"])
def test_all_routing_statuses_are_supported(record, status):
    updated = replace(record, routing_status=status)
    assert updated.routing_status == status


def test_invalid_routing_status_is_rejected(record):
    with pytest.raises(ValueError, match="routing_status"):
        replace(record, routing_status="unknown")


def test_optional_token_counts_are_supported(record):
    updated = replace(
        record,
        prompt_tokens=120,
        completion_tokens=35,
    )

    assert updated.to_dict()["prompt_tokens"] == 120
    assert updated.to_dict()["completion_tokens"] == 35


@pytest.mark.parametrize("value", [-1, 1.5, True, "10"])
def test_invalid_token_counts_are_rejected(record, value):
    with pytest.raises(ValueError, match="prompt_tokens"):
        replace(record, prompt_tokens=value)


def test_invalid_prompt_hash_is_rejected(record):
    with pytest.raises(ValueError, match="prompt_sha256"):
        replace(record, prompt_sha256="not-a-valid-hash")


def test_invalid_wall_time_is_rejected(record):
    for value in (-1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="wall_seconds"):
            replace(record, wall_seconds=value)


def test_json_serialization_is_valid_and_preserves_metadata(record):
    decoded = json.loads(record.to_json())

    assert decoded["routing_status"] == "routed"
    assert decoded["prompt_sha256"] == "a" * 64
    assert decoded["topics"] == ["refunds_and_returns"]


def test_serialization_is_deterministic(record):
    assert record.to_json() == record.to_json()


def test_raw_customer_messages_and_responses_are_not_accepted(record):
    with pytest.raises(TypeError):
        InteractionRecord(
            **record.to_dict(),
            customer_message="Customer email: private@example.com",
        )

    with pytest.raises(TypeError):
        InteractionRecord(
            **record.to_dict(),
            assistant_response="Your order is being processed.",
        )


def test_serialized_record_contains_no_conversation_text(record):
    serialized = record.to_json()

    assert "customer_message" not in serialized
    assert "assistant_response" not in serialized
    assert "private@example.com" not in serialized


def test_invalid_schema_version_is_rejected(record):
    with pytest.raises(ValueError, match="schema version"):
        replace(record, schema_version="99.0")


def test_empty_topic_and_team_entries_are_rejected(record):
    with pytest.raises(ValueError, match="topics"):
        replace(record, topics=("",))

    with pytest.raises(ValueError, match="team_keys"):
        replace(record, team_keys=("",))


def test_empty_metadata_strings_are_rejected(record):
    with pytest.raises(ValueError, match="prompt_version"):
        replace(record, prompt_version=" ")

@pytest.mark.parametrize("value", [None, 1, [], {}])
def test_invalid_routing_status_type_is_rejected(record, value):
    with pytest.raises(ValueError, match="routing_status"):
        replace(record, routing_status=value)


@pytest.mark.parametrize("field", ["topics", "team_keys"])
def test_duplicate_metadata_entries_are_rejected(record, field):
    with pytest.raises(ValueError, match="duplicates"):
        replace(record, **{field: ("same", "same")})


@pytest.mark.parametrize("field", ["topics", "team_keys"])
def test_untrimmed_metadata_entries_are_rejected(record, field):
    with pytest.raises(ValueError, match="trimmed"):
        replace(record, **{field: (" value ",)})


def test_model_called_can_be_true_for_any_routing_status(record):
    for status in ("routed", "ambiguous", "ordinary"):
        updated = replace(record, routing_status=status, model_called=True)
        assert updated.model_called is True

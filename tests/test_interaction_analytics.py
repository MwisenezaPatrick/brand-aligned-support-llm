"""Tests for interaction analytics and JSONL loading."""

import json

import pytest

from training.inference.interaction_analytics import (
    analyze_interactions,
    load_interaction_records,
)
from training.inference.interaction_record import InteractionRecord


def make_record(
    status="ordinary",
    model_called=True,
    prompt_tokens=10,
    completion_tokens=5,
    wall_seconds=0.5,
):
    return InteractionRecord(
        routing_status=status,
        topics=("general_question",),
        team_keys=("customer_support",),
        model_called=model_called,
        prompt_version="support-system-v1",
        profile_version="nairobitech-brand-profile-v1",
        prompt_sha256="a" * 64,
        finish_reason="stop" if model_called else "python_routed",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        wall_seconds=wall_seconds,
    )


def test_analyzes_routing_counts_and_percentages():
    result = analyze_interactions([
        make_record("ordinary"),
        make_record("routed", False, None, None, 0.0),
        make_record("ambiguous", False, None, None, 0.0),
        make_record("ordinary"),
    ])

    assert result.total_interactions == 4
    assert result.routing_counts == {
        "routed": 1,
        "ambiguous": 1,
        "ordinary": 2,
    }
    assert result.routing_percentages == {
        "routed": 25.0,
        "ambiguous": 25.0,
        "ordinary": 50.0,
    }


def test_analyzes_model_usage():
    result = analyze_interactions([
        make_record("ordinary", True),
        make_record("routed", False, None, None, 0.0),
        make_record("ordinary", True),
        make_record("ambiguous", False, None, None, 0.0),
    ])

    assert result.model_calls == 2
    assert result.model_call_rate_percent == 50.0


def test_analyzes_token_totals_and_measurement_counts():
    result = analyze_interactions([
        make_record(prompt_tokens=10, completion_tokens=5),
        make_record(prompt_tokens=None, completion_tokens=7),
        make_record(
            "routed", False, prompt_tokens=None, completion_tokens=None,
            wall_seconds=0.0,
        ),
    ])

    assert result.total_prompt_tokens == 10
    assert result.prompt_token_records == 1
    assert result.total_completion_tokens == 12
    assert result.completion_token_records == 2


def test_analyzes_model_latency_only():
    result = analyze_interactions([
        make_record(wall_seconds=0.2),
        make_record(wall_seconds=0.6),
        make_record("routed", False, None, None, 0.0),
    ])

    assert result.average_model_wall_seconds == pytest.approx(0.4)
    assert result.minimum_model_wall_seconds == pytest.approx(0.2)
    assert result.maximum_model_wall_seconds == pytest.approx(0.6)


def test_empty_input_returns_zero_counts():
    result = analyze_interactions([])

    assert result.total_interactions == 0
    assert result.model_calls == 0
    assert result.model_call_rate_percent == 0.0
    assert result.routing_counts == {
        "routed": 0,
        "ambiguous": 0,
        "ordinary": 0,
    }
    assert all(value == 0.0 for value in result.routing_percentages.values())
    assert result.total_prompt_tokens == 0
    assert result.total_completion_tokens == 0
    assert result.average_model_wall_seconds is None
    assert result.minimum_model_wall_seconds is None
    assert result.maximum_model_wall_seconds is None


def test_accepts_generator_input():
    result = analyze_interactions(make_record() for _ in range(3))

    assert result.total_interactions == 3
    assert result.model_calls == 3


def test_rejects_non_record_items():
    with pytest.raises(TypeError, match="every item"):
        analyze_interactions([make_record(), {"invalid": "record"}])


@pytest.mark.parametrize("invalid_input", ["text", b"bytes", {"record": "value"}])
def test_rejects_invalid_iterable_inputs(invalid_input):
    with pytest.raises(TypeError):
        analyze_interactions(invalid_input)


def test_loads_valid_jsonl_records(tmp_path):
    destination = tmp_path / "records.jsonl"
    expected = [make_record(), make_record("routed", False, None, None, 0.0)]

    destination.write_text(
        "".join(record.to_json() + "\n" for record in expected),
        encoding="utf-8",
    )

    records = load_interaction_records(destination)

    assert records == expected


def test_loads_empty_jsonl_file(tmp_path):
    destination = tmp_path / "empty.jsonl"
    destination.write_text("", encoding="utf-8")

    assert load_interaction_records(destination) == []


def test_rejects_malformed_json_with_line_number(tmp_path):
    destination = tmp_path / "invalid.jsonl"
    destination.write_text(
        make_record().to_json() + "\n" + "{invalid json}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="line 2"):
        load_interaction_records(destination)


def test_rejects_non_object_json_line(tmp_path):
    destination = tmp_path / "invalid.jsonl"
    destination.write_text('"not an object"\n', encoding="utf-8")

    with pytest.raises(ValueError, match="line 1"):
        load_interaction_records(destination)


def test_rejects_missing_fields(tmp_path):
    destination = tmp_path / "invalid.jsonl"
    data = make_record().to_dict()
    del data["routing_status"]
    destination.write_text(json.dumps(data) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing record fields"):
        load_interaction_records(destination)


def test_rejects_unexpected_fields(tmp_path):
    destination = tmp_path / "invalid.jsonl"
    data = make_record().to_dict()
    data["customer_message"] = "private content"
    destination.write_text(json.dumps(data) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected record fields"):
        load_interaction_records(destination)


def test_rejects_invalid_record_values(tmp_path):
    destination = tmp_path / "invalid.jsonl"
    data = make_record().to_dict()
    data["routing_status"] = "unknown"
    destination.write_text(json.dumps(data) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="line 1"):
        load_interaction_records(destination)


def test_rejects_non_array_topics(tmp_path):
    destination = tmp_path / "invalid.jsonl"
    data = make_record().to_dict()
    data["topics"] = "general_question"
    destination.write_text(json.dumps(data) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="topics must be a JSON array"):
        load_interaction_records(destination)


def test_rejects_blank_lines(tmp_path):
    destination = tmp_path / "invalid.jsonl"
    destination.write_text(make_record().to_json() + "\n\n", encoding="utf-8")

    with pytest.raises(ValueError, match="line 2"):
        load_interaction_records(destination)


def test_analytics_do_not_contain_conversation_text():
    result = analyze_interactions([make_record()])

    assert not hasattr(result, "customer_message")
    assert not hasattr(result, "assistant_response")


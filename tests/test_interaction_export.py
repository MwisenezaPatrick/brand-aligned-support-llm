"""Tests for privacy-conscious interaction record JSONL export."""

import json

import pytest

from training.inference.interaction_export import export_interaction_records
from training.inference.interaction_record import InteractionRecord


def make_record(status="ordinary", model_called=True):
    return InteractionRecord(
        routing_status=status,
        topics=("general_question",),
        team_keys=("customer_support",),
        model_called=model_called,
        prompt_version="support-system-v1",
        profile_version="nairobitech-brand-profile-v1",
        prompt_sha256="a" * 64,
        finish_reason="stop" if model_called else "python_routed",
        prompt_tokens=5 if model_called else None,
        completion_tokens=4 if model_called else None,
        wall_seconds=0.25 if model_called else 0.0,
    )


def test_exports_one_json_object_per_line(tmp_path):
    destination = tmp_path / "interactions.jsonl"
    records = [make_record(), make_record("routed", False)]

    count = export_interaction_records(records, destination)

    lines = destination.read_text(encoding="utf-8").splitlines()
    assert count == 2
    assert len(lines) == 2
    assert [json.loads(line)["routing_status"] for line in lines] == [
        "ordinary",
        "routed",
    ]


def test_exports_generator_input(tmp_path):
    destination = tmp_path / "interactions.jsonl"

    count = export_interaction_records(
        (make_record() for _ in range(3)),
        destination,
    )

    assert count == 3
    assert len(destination.read_text(encoding="utf-8").splitlines()) == 3


def test_empty_input_creates_empty_file(tmp_path):
    destination = tmp_path / "empty.jsonl"

    count = export_interaction_records([], destination)

    assert count == 0
    assert destination.read_bytes() == b""


def test_existing_file_is_protected_by_default(tmp_path):
    destination = tmp_path / "interactions.jsonl"
    original = '{"existing":true}\n'
    destination.write_text(original, encoding="utf-8")

    with pytest.raises(FileExistsError):
        export_interaction_records([make_record()], destination)

    assert destination.read_text(encoding="utf-8") == original


def test_explicit_overwrite_replaces_existing_file(tmp_path):
    destination = tmp_path / "interactions.jsonl"
    destination.write_text('{"old":true}\n', encoding="utf-8")

    count = export_interaction_records(
        [make_record()],
        destination,
        overwrite=True,
    )

    lines = destination.read_text(encoding="utf-8").splitlines()
    assert count == 1
    assert len(lines) == 1
    assert json.loads(lines[0])["routing_status"] == "ordinary"


def test_append_preserves_existing_records(tmp_path):
    destination = tmp_path / "interactions.jsonl"
    first = make_record("routed", False)
    second = make_record("ordinary", True)

    export_interaction_records([first], destination)
    count = export_interaction_records([second], destination, append=True)

    lines = destination.read_text(encoding="utf-8").splitlines()
    assert count == 1
    assert len(lines) == 2
    assert json.loads(lines[0]) == first.to_dict()
    assert json.loads(lines[1]) == second.to_dict()


def test_append_adds_separator_if_existing_file_has_no_final_newline(tmp_path):
    destination = tmp_path / "interactions.jsonl"
    first = make_record("routed", False)
    second = make_record("ordinary", True)
    destination.write_text(first.to_json(), encoding="utf-8")

    export_interaction_records([second], destination, append=True)

    lines = destination.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0]) == first.to_dict()
    assert json.loads(lines[1]) == second.to_dict()


def test_invalid_record_is_rejected_before_file_creation(tmp_path):
    destination = tmp_path / "interactions.jsonl"

    with pytest.raises(TypeError, match="every item"):
        export_interaction_records([make_record(), {"not": "a record"}], destination)

    assert not destination.exists()


def test_invalid_record_does_not_modify_existing_file(tmp_path):
    destination = tmp_path / "interactions.jsonl"
    original = '{"existing":true}\n'
    destination.write_text(original, encoding="utf-8")

    with pytest.raises(TypeError, match="every item"):
        export_interaction_records(
            [make_record(), object()],
            destination,
            overwrite=True,
        )

    assert destination.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("invalid_input", ["text", b"bytes", {"record": "value"}])
def test_rejects_non_record_iterable_inputs(tmp_path, invalid_input):
    with pytest.raises(TypeError):
        export_interaction_records(invalid_input, tmp_path / "invalid.jsonl")


def test_append_and_overwrite_cannot_both_be_enabled(tmp_path):
    with pytest.raises(ValueError, match="cannot both be true"):
        export_interaction_records(
            [make_record()],
            tmp_path / "interactions.jsonl",
            append=True,
            overwrite=True,
        )


def test_missing_parent_directory_is_not_created(tmp_path):
    destination = tmp_path / "missing" / "interactions.jsonl"

    with pytest.raises(FileNotFoundError):
        export_interaction_records([make_record()], destination)

    assert not destination.parent.exists()


def test_exported_jsonl_contains_metadata_not_conversation_text(tmp_path):
    destination = tmp_path / "interactions.jsonl"

    export_interaction_records([make_record()], destination)
    exported = destination.read_text(encoding="utf-8")

    assert "customer_message" not in exported
    assert "assistant_response" not in exported
    assert "prompt_sha256" in exported
    assert "routing_status" in exported


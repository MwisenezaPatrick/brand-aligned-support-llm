"""End-to-end tests for the interaction record pipeline."""

import json

import httpx
import pytest

from training.inference.interaction_analytics import (
    analyze_interactions,
    load_interaction_records,
)
from training.inference.interaction_export import export_interaction_records
from training.inference.llama_client import LlamaServerClient
from training.inference.prompting import PromptedChat, load_system_prompt


def user(message):
    return {"role": "user", "content": message}


def make_mock_client():
    """Create a model client that returns a deterministic test response."""
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))

        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "PRIVATE_ASSISTANT_RESPONSE_6B42C8",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 4,
                },
                "timings": {},
            },
        )

    client = LlamaServerClient(
        base_url="http://127.0.0.1:8080",
        transport=httpx.MockTransport(handler),
    )

    return client, requests


def test_complete_interaction_pipeline(tmp_path):
    system = load_system_prompt()
    client, model_requests = make_mock_client()
    assistant = PromptedChat(system, client)

    customer_messages = [
        "PRIVATE_ROUTED_MESSAGE_9F31A7: Does the bottle have a lid?",
        "PRIVATE_AMBIGUOUS_MESSAGE_8A21B4: I have a problem with my order.",
        "PRIVATE_ORDINARY_MESSAGE_7C52D9",
    ]

    replies = [
        assistant.ask([user(message)])
        for message in customer_messages[:2]
    ]

    replies.append(
        assistant.ask([
            user(customer_messages[2]),
            user("What can you help me with?"),
        ])
    )

    assert [reply.routing.status for reply in replies] == [
        "routed",
        "ambiguous",
        "ordinary",
    ]

    assert [reply.model_called for reply in replies] == [
        False,
        False,
        True,
    ]

    assert len(model_requests) == 1

    records = [reply.interaction_record for reply in replies]

    destination = tmp_path / "interaction_pipeline.jsonl"

    exported_count = export_interaction_records(records, destination)

    assert exported_count == 3
    assert destination.exists()

    exported_text = destination.read_text(encoding="utf-8")
    exported_lines = exported_text.splitlines()

    assert len(exported_lines) == 3

    # Confirm every exported line is valid JSON.
    for line in exported_lines:
        assert isinstance(json.loads(line), dict)

    # Reload the exported records and compare them with the originals.
    loaded_records = load_interaction_records(destination)

    assert loaded_records == records

    # Analyze the records that were actually exported and reloaded.
    analytics = analyze_interactions(loaded_records)

    assert analytics.total_interactions == 3

    assert analytics.routing_counts == {
        "routed": 1,
        "ambiguous": 1,
        "ordinary": 1,
    }

    assert analytics.routing_percentages == pytest.approx({
        "routed": 100 / 3,
        "ambiguous": 100 / 3,
        "ordinary": 100 / 3,
    })

    assert analytics.model_calls == 1
    assert analytics.model_call_rate_percent == pytest.approx(100 / 3)

    assert analytics.total_prompt_tokens == 5
    assert analytics.prompt_token_records == 1

    assert analytics.total_completion_tokens == 4
    assert analytics.completion_token_records == 1

    assert analytics.average_model_wall_seconds is not None
    assert analytics.minimum_model_wall_seconds is not None
    assert analytics.maximum_model_wall_seconds is not None

    assert analytics.minimum_model_wall_seconds >= 0
    assert (
        analytics.minimum_model_wall_seconds
        <= analytics.average_model_wall_seconds
        <= analytics.maximum_model_wall_seconds
    )

    # Verify that customer and assistant conversation text was not exported.
    for private_text in customer_messages:
        assert private_text not in exported_text

    assert "PRIVATE_ROUTED_MESSAGE_9F31A7" not in exported_text
    assert "PRIVATE_AMBIGUOUS_MESSAGE_8A21B4" not in exported_text
    assert "PRIVATE_ORDINARY_MESSAGE_7C52D9" not in exported_text
    assert "PRIVATE_ASSISTANT_RESPONSE_6B42C8" not in exported_text



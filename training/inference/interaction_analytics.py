"""Analyze privacy-conscious support interaction records."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from training.inference.interaction_record import InteractionRecord


_VALID_STATUSES = ("routed", "ambiguous", "ordinary")
_RECORD_FIELDS = {
    "schema_version",
    "routing_status",
    "topics",
    "team_keys",
    "model_called",
    "prompt_version",
    "profile_version",
    "prompt_sha256",
    "finish_reason",
    "prompt_tokens",
    "completion_tokens",
    "wall_seconds",
}


@dataclass(frozen=True)
class InteractionAnalytics:
    """Aggregate operational metrics for support interactions."""

    total_interactions: int
    routing_counts: dict[str, int]
    routing_percentages: dict[str, float]
    model_calls: int
    model_call_rate_percent: float
    total_prompt_tokens: int
    prompt_token_records: int
    total_completion_tokens: int
    completion_token_records: int
    average_model_wall_seconds: float | None
    minimum_model_wall_seconds: float | None
    maximum_model_wall_seconds: float | None


def load_interaction_records(
    path: str | Path,
) -> list[InteractionRecord]:
    """Load and strictly validate metadata-only JSONL records.

    Every non-empty line must contain exactly one valid InteractionRecord.
    Invalid lines raise ValueError with their line number.
    """
    records: list[InteractionRecord] = []

    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                data = json.loads(line)

                if not isinstance(data, dict):
                    raise ValueError("each JSONL line must contain a JSON object")

                missing = _RECORD_FIELDS - data.keys()
                unexpected = data.keys() - _RECORD_FIELDS

                if missing:
                    raise ValueError(
                        f"missing record fields: {', '.join(sorted(missing))}"
                    )

                if unexpected:
                    raise ValueError(
                        f"unexpected record fields: {', '.join(sorted(unexpected))}"
                    )

                if not isinstance(data["topics"], list):
                    raise ValueError("topics must be a JSON array")

                if not isinstance(data["team_keys"], list):
                    raise ValueError("team_keys must be a JSON array")

                data["topics"] = tuple(data["topics"])
                data["team_keys"] = tuple(data["team_keys"])

                records.append(InteractionRecord(**data))

            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"invalid interaction record on line {line_number}: {exc}"
                ) from exc

    return records


def analyze_interactions(
    records: Iterable[InteractionRecord],
) -> InteractionAnalytics:
    """Calculate routing, model usage, token, and latency metrics."""
    if isinstance(records, (str, bytes, dict)):
        raise TypeError("records must be an iterable of InteractionRecord objects")

    if not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of InteractionRecord objects")

    validated: list[InteractionRecord] = []

    for record in records:
        if not isinstance(record, InteractionRecord):
            raise TypeError("every item must be an InteractionRecord")
        validated.append(record)

    total = len(validated)

    routing_counts = {
        status: sum(record.routing_status == status for record in validated)
        for status in _VALID_STATUSES
    }

    routing_percentages = {
        status: (count / total * 100 if total else 0.0)
        for status, count in routing_counts.items()
    }

    model_records = [record for record in validated if record.model_called]

    prompt_values = [
        record.prompt_tokens
        for record in validated
        if record.prompt_tokens is not None
    ]

    completion_values = [
        record.completion_tokens
        for record in validated
        if record.completion_tokens is not None
    ]

    latencies = [record.wall_seconds for record in model_records]

    return InteractionAnalytics(
        total_interactions=total,
        routing_counts=routing_counts,
        routing_percentages=routing_percentages,
        model_calls=len(model_records),
        model_call_rate_percent=(
            len(model_records) / total * 100 if total else 0.0
        ),
        total_prompt_tokens=sum(prompt_values),
        prompt_token_records=len(prompt_values),
        total_completion_tokens=sum(completion_values),
        completion_token_records=len(completion_values),
        average_model_wall_seconds=(
            sum(latencies) / len(latencies) if latencies else None
        ),
        minimum_model_wall_seconds=min(latencies) if latencies else None,
        maximum_model_wall_seconds=max(latencies) if latencies else None,
    )

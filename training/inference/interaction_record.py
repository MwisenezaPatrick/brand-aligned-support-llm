"""Privacy-conscious metadata records for support interactions.

Records contain operational metadata only. Customer messages and assistant
response text are intentionally not accepted or serialized.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass


SCHEMA_VERSION = "1.0"
_VALID_STATUSES = {"routed", "ambiguous", "ordinary"}
_SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")


@dataclass(frozen=True)
class InteractionRecord:
    """Validated, metadata-only record of one support interaction."""

    routing_status: str
    topics: tuple[str, ...]
    team_keys: tuple[str, ...]
    model_called: bool
    prompt_version: str
    profile_version: str
    prompt_sha256: str
    finish_reason: str
    prompt_tokens: int | None
    completion_tokens: int | None
    wall_seconds: float

    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("unsupported interaction record schema version")

        if not isinstance(self.routing_status, str) or self.routing_status not in _VALID_STATUSES:
            raise ValueError("routing_status must be routed, ambiguous, or ordinary")

        for field_name, values in (
            ("topics", self.topics),
            ("team_keys", self.team_keys),
        ):
            if not isinstance(values, tuple) or not all(
                isinstance(value, str) and value.strip() == value and value
                for value in values
            ):
                raise ValueError(
                    f"{field_name} must be a tuple of non-empty, trimmed strings"
                )
            if len(values) != len(set(values)):
                raise ValueError(f"{field_name} must not contain duplicates")

        if not isinstance(self.model_called, bool):
            raise TypeError("model_called must be a boolean")

        for field_name, value in (
            ("prompt_version", self.prompt_version),
            ("profile_version", self.profile_version),
            ("finish_reason", self.finish_reason),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")

        if not isinstance(self.prompt_sha256, str) or not _SHA256_PATTERN.fullmatch(
            self.prompt_sha256
        ):
            raise ValueError("prompt_sha256 must contain exactly 64 hexadecimal characters")

        for field_name, value in (
            ("prompt_tokens", self.prompt_tokens),
            ("completion_tokens", self.completion_tokens),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{field_name} must be a non-negative integer or None")

        if (
            isinstance(self.wall_seconds, bool)
            or not isinstance(self.wall_seconds, (int, float))
            or not math.isfinite(self.wall_seconds)
            or self.wall_seconds < 0
        ):
            raise ValueError("wall_seconds must be a finite, non-negative number")

    def to_dict(self) -> dict:
        """Return a JSON-compatible dictionary containing metadata only."""
        data = asdict(self)
        data["topics"] = list(self.topics)
        data["team_keys"] = list(self.team_keys)
        return data

    def to_json(self) -> str:
        """Serialize deterministically; reject non-standard JSON numbers."""
        return json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

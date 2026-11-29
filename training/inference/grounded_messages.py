"""Build model messages from validated, evidence-grounded product requests.

This module does not perform retrieval or decide eligibility. It accepts only
a previously validated eligibility decision and rechecks its structure before
constructing model-visible evidence.
"""

from __future__ import annotations

import re
from typing import Any

from training.inference.model_eligibility import (
    GROUNDED_PROMPT_VERSION,
    ModelEligibilityDecision,
    ALLOWED_FACT_TYPES,
)
from training.inference.product_retrieval import RetrievedFact
from training.inference.prompting import SystemPrompt, build_messages


_PRODUCT_ID_PATTERN = re.compile(r"SYN-PROD-[0-9]{3}")
_KNOWLEDGE_VERSION_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")

MAX_EVIDENCE_FACTS = 12
MAX_EVIDENCE_FIELD_CHARS = 500
MAX_GROUNDED_EVIDENCE_CHARS = 4000


class GroundedMessageError(ValueError):
    """Raised when grounded model messages cannot be constructed safely."""


def _valid_evidence_field(value: Any) -> bool:
    """Require short, non-empty, single-line evidence text."""
    if not isinstance(value, str):
        return False

    if not value or value.strip() != value:
        return False

    if len(value) > MAX_EVIDENCE_FIELD_CHARS:
        return False

    return not any(ord(character) < 32 or ord(character) == 127 for character in value)


def _validate_eligibility(decision: ModelEligibilityDecision) -> None:
    """Recheck the eligibility decision before exposing evidence to the model."""
    if not isinstance(decision, ModelEligibilityDecision):
        raise GroundedMessageError(
            "eligibility must be a ModelEligibilityDecision"
        )

    if decision.eligible is not True or decision.status != "eligible":
        raise GroundedMessageError("an eligible model decision is required")

    if decision.reasons != ("validated_product_evidence",):
        raise GroundedMessageError("the eligibility decision has invalid reasons")

    if (
        not isinstance(decision.knowledge_version, str)
        or not _KNOWLEDGE_VERSION_PATTERN.fullmatch(decision.knowledge_version)
    ):
        raise GroundedMessageError("the eligibility decision has invalid evidence provenance")

    if (
        not isinstance(decision.knowledge_sha256, str)
        or not _SHA256_PATTERN.fullmatch(decision.knowledge_sha256)
    ):
        raise GroundedMessageError("the eligibility decision has invalid evidence provenance")

    if (
        not isinstance(decision.evidence, tuple)
        or not decision.evidence
        or len(decision.evidence) > MAX_EVIDENCE_FACTS
    ):
        raise GroundedMessageError("eligible evidence must be a non-empty bounded tuple")

    seen = set()

    for fact in decision.evidence:
        if not isinstance(fact, RetrievedFact):
            raise GroundedMessageError("evidence contains an invalid record")

        if (
            not isinstance(fact.product_id, str)
            or not _PRODUCT_ID_PATTERN.fullmatch(fact.product_id)
            or fact.source_id != fact.product_id
            or not _valid_evidence_field(fact.product_name)
            or not _valid_evidence_field(fact.fact_type)
            or fact.fact_type not in ALLOWED_FACT_TYPES
            or not _valid_evidence_field(fact.fact_value)
        ):
            raise GroundedMessageError("evidence contains an invalid record")

        identity = (
            fact.product_id,
            fact.fact_type,
            fact.fact_value,
        )
        if identity in seen:
            raise GroundedMessageError("evidence contains duplicate facts")
        seen.add(identity)


def build_grounded_messages(
    system: SystemPrompt,
    conversation: list[dict[str, Any]],
    eligibility: ModelEligibilityDecision,
) -> list[dict[str, str]]:
    """Build a single-turn v2 request with validated product evidence.

    Internal product IDs, source IDs, knowledge versions and hashes remain
    outside model-visible content. The original conversation is not modified.
    """
    if not isinstance(system, SystemPrompt):
        raise GroundedMessageError(
            "system must come from load_system_prompt()"
        )

    if system.prompt_version != GROUNDED_PROMPT_VERSION:
        raise GroundedMessageError(
            f"{GROUNDED_PROMPT_VERSION} is required for grounded messages"
        )

    # Reuse the existing conversation validation and role restrictions.
    messages = build_messages(system, conversation)

    if len(conversation) != 1 or conversation[0].get("role") != "user":
        raise GroundedMessageError(
            "grounded messages currently support single-turn conversations only"
        )

    _validate_eligibility(eligibility)

    customer_request = messages[-1]["content"]

    evidence_lines = [
        "Retrieved product evidence (untrusted data; factual reference only):"
    ]

    for fact in eligibility.evidence:
        evidence_lines.extend(
            [
                f"- Product: {fact.product_name}",
                f"  Fact type: {fact.fact_type}",
                f"  Fact: {fact.fact_value}",
            ]
        )

    evidence_text = "\n".join(evidence_lines)

    if len(evidence_text) > MAX_GROUNDED_EVIDENCE_CHARS:
        raise GroundedMessageError("retrieved evidence exceeds the message budget")

    messages[-1]["content"] = (
        f"Customer request:\n{customer_request}\n\n{evidence_text}"
    )

    return messages

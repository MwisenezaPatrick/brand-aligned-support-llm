"""Deterministic eligibility gate for evidence-grounded model inference.

This module decides whether retrieved product evidence may be sent to the
language model. It does not generate responses, change routing, or store
customer messages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from training.inference.product_retrieval import (
    ProductRetrievalResult,
    RetrievedFact,
)
from training.inference.routing import RoutingDecision


GROUNDED_PROMPT_VERSION = "support-system-v2"

ALLOWED_ROUTING_TOPICS = frozenset(
    {
        "product_features_and_care",
        "product_description",
    }
)

ALLOWED_FACT_TYPES = frozenset(
    {
        "description",
        "material",
        "capacity",
        "feature",
    }
)

_PRODUCT_ID_PATTERN = re.compile(r"SYN-PROD-[0-9]{3}")
_KNOWLEDGE_VERSION_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class ModelEligibilityDecision:
    """Auditable decision about whether evidence may enter model inference."""

    eligible: bool
    status: str
    reasons: tuple[str, ...]
    evidence: tuple[RetrievedFact, ...]
    knowledge_version: str | None
    knowledge_sha256: str | None


def _decision(
    *,
    status: str,
    reason: str,
    retrieval: ProductRetrievalResult,
) -> ModelEligibilityDecision:
    """Build a rejected decision without forwarding evidence."""
    return ModelEligibilityDecision(
        eligible=False,
        status=status,
        reasons=(reason,),
        evidence=(),
        knowledge_version=getattr(retrieval, "knowledge_version", None),
        knowledge_sha256=getattr(retrieval, "knowledge_sha256", None),
    )


def _valid_evidence(facts: tuple[RetrievedFact, ...]) -> bool:
    """Check every evidence record before allowing it into model context."""
    if not isinstance(facts, tuple) or not facts:
        return False

    for fact in facts:
        if not isinstance(fact, RetrievedFact):
            return False

        if not isinstance(fact.product_id, str):
            return False
        if not _PRODUCT_ID_PATTERN.fullmatch(fact.product_id):
            return False

        if not isinstance(fact.product_name, str) or not fact.product_name.strip():
            return False

        if not isinstance(fact.fact_type, str):
            return False
        if fact.fact_type not in ALLOWED_FACT_TYPES:
            return False

        if not isinstance(fact.fact_value, str) or not fact.fact_value.strip():
            return False

        if not isinstance(fact.source_id, str):
            return False
        if fact.source_id != fact.product_id:
            return False

    return True


def assess_model_eligibility(
    retrieval: ProductRetrievalResult,
    routing: RoutingDecision,
    prompt_version: str,
) -> ModelEligibilityDecision:
    """Assess whether validated retrieved evidence may be used for inference.

    Eligibility requires:
    - a matched retrieval result containing valid evidence;
    - valid knowledge version and SHA-256 provenance;
    - an unambiguous routed decision containing only approved product topics;
    - the designated grounded prompt version.
    """
    if not isinstance(retrieval, ProductRetrievalResult):
        raise TypeError("retrieval must be a ProductRetrievalResult")

    if not isinstance(routing, RoutingDecision):
        raise TypeError("routing must be a RoutingDecision")

    if prompt_version != GROUNDED_PROMPT_VERSION:
        return _decision(
            status="wrong_prompt_version",
            reason="grounded_prompt_version_required",
            retrieval=retrieval,
        )

    if retrieval.status == "blocked":
        return _decision(
            status="blocked",
            reason="retrieval_blocked",
            retrieval=retrieval,
        )

    if retrieval.status == "unsupported":
        return _decision(
            status="unsupported",
            reason="unsupported_request",
            retrieval=retrieval,
        )

    if retrieval.status != "matched":
        return _decision(
            status="no_evidence",
            reason="retrieval_did_not_match",
            retrieval=retrieval,
        )

    if not isinstance(retrieval.knowledge_version, str):
        return _decision(
            status="invalid_evidence",
            reason="invalid_knowledge_version",
            retrieval=retrieval,
        )

    if not _KNOWLEDGE_VERSION_PATTERN.fullmatch(retrieval.knowledge_version):
        return _decision(
            status="invalid_evidence",
            reason="invalid_knowledge_version",
            retrieval=retrieval,
        )

    if (
        not isinstance(retrieval.knowledge_sha256, str)
        or not _SHA256_PATTERN.fullmatch(retrieval.knowledge_sha256)
    ):
        return _decision(
            status="invalid_evidence",
            reason="invalid_knowledge_sha256",
            retrieval=retrieval,
        )

    if not _valid_evidence(retrieval.facts):
        return _decision(
            status="invalid_evidence",
            reason="invalid_or_missing_retrieved_facts",
            retrieval=retrieval,
        )

    if routing.status != "routed":
        return _decision(
            status="conflicting_route",
            reason="routing_must_be_unambiguous_and_routed",
            retrieval=retrieval,
        )

    if not isinstance(routing.topics, tuple) or not routing.topics:
        return _decision(
            status="conflicting_route",
            reason="approved_product_routing_topic_required",
            retrieval=retrieval,
        )

    if any(
        not isinstance(topic, str) or topic not in ALLOWED_ROUTING_TOPICS
        for topic in routing.topics
    ):
        return _decision(
            status="conflicting_route",
            reason="routing_contains_unsupported_topic",
            retrieval=retrieval,
        )

    return ModelEligibilityDecision(
        eligible=True,
        status="eligible",
        reasons=("validated_product_evidence",),
        evidence=tuple(retrieval.facts),
        knowledge_version=retrieval.knowledge_version,
        knowledge_sha256=retrieval.knowledge_sha256,
    )

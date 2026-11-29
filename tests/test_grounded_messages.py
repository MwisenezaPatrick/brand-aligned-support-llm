"""Tests for constructing evidence-grounded model messages."""

from dataclasses import replace
from pathlib import Path

import pytest

from training.inference.grounded_messages import (
    GroundedMessageError,
    build_grounded_messages,
)
from training.inference.model_eligibility import (
    GROUNDED_PROMPT_VERSION,
    ModelEligibilityDecision,
    assess_model_eligibility,
)
from training.inference.product_retrieval import retrieve_product_facts
from training.inference.prompting import load_system_prompt
from training.inference.routing import RoutingDecision


ROOT = Path(__file__).resolve().parents[1]
V2_TEMPLATE = ROOT / "prompts" / "support_system_v2.md"


@pytest.fixture
def v2_system():
    return load_system_prompt(template_path=V2_TEMPLATE)


@pytest.fixture
def valid_request():
    question = "Describe the premium kettle."
    retrieval = retrieve_product_facts(question)
    routing = RoutingDecision(
        status="routed",
        topics=("product_description",),
        team_keys=("product_team",),
    )
    eligibility = assess_model_eligibility(
        retrieval,
        routing,
        GROUNDED_PROMPT_VERSION,
    )
    assert eligibility.eligible
    return question, eligibility


def test_builds_messages_with_v2_and_validated_evidence(
    v2_system, valid_request
):
    question, eligibility = valid_request

    messages = build_grounded_messages(
        v2_system,
        [{"role": "user", "content": question}],
        eligibility,
    )

    assert len(messages) == 2
    assert messages[0] == {
        "role": "system",
        "content": v2_system.body,
    }
    assert messages[1]["role"] == "user"
    assert question in messages[1]["content"]
    assert "premium kettle" in messages[1]["content"]
    assert "description" in messages[1]["content"]
    assert "An electric kettle for heating water." in messages[1]["content"]


def test_model_visible_evidence_excludes_internal_identifiers(
    v2_system, valid_request
):
    question, eligibility = valid_request

    messages = build_grounded_messages(
        v2_system,
        [{"role": "user", "content": question}],
        eligibility,
    )

    visible_text = messages[1]["content"]

    assert "SYN-PROD-003" not in visible_text
    assert eligibility.evidence[0].source_id not in visible_text
    assert eligibility.knowledge_version not in visible_text
    assert eligibility.knowledge_sha256 not in visible_text


def test_rejects_v1_prompt(valid_request):
    question, eligibility = valid_request
    v1_system = load_system_prompt()

    with pytest.raises(GroundedMessageError, match="support-system-v2"):
        build_grounded_messages(
            v1_system,
            [{"role": "user", "content": question}],
            eligibility,
        )


def test_rejects_ineligible_decision(v2_system, valid_request):
    question, eligibility = valid_request
    rejected = replace(
        eligibility,
        eligible=False,
        status="no_evidence",
        evidence=(),
    )

    with pytest.raises(GroundedMessageError, match="eligible"):
        build_grounded_messages(
            v2_system,
            [{"role": "user", "content": question}],
            rejected,
        )


def test_rejects_multiple_messages_for_initial_grounded_flow(
    v2_system, valid_request
):
    question, eligibility = valid_request
    conversation = [
        {"role": "user", "content": "Tell me about the kettle."},
        {"role": "assistant", "content": "It is a useful appliance."},
        {"role": "user", "content": question},
    ]

    with pytest.raises(GroundedMessageError, match="single-turn"):
        build_grounded_messages(v2_system, conversation, eligibility)


def test_rejects_forged_decision_with_invalid_product_id(
    v2_system, valid_request
):
    question, eligibility = valid_request
    forged_fact = replace(
        eligibility.evidence[0],
        product_id="NOT-A-VALID-ID",
    )
    forged = replace(eligibility, evidence=(forged_fact,))

    with pytest.raises(GroundedMessageError, match="evidence"):
        build_grounded_messages(
            v2_system,
            [{"role": "user", "content": question}],
            forged,
        )


def test_rejects_forged_decision_with_mismatched_source_id(
    v2_system, valid_request
):
    question, eligibility = valid_request
    forged_fact = replace(
        eligibility.evidence[0],
        source_id="SYN-PROD-999",
    )
    forged = replace(eligibility, evidence=(forged_fact,))

    with pytest.raises(GroundedMessageError, match="evidence"):
        build_grounded_messages(
            v2_system,
            [{"role": "user", "content": question}],
            forged,
        )


def test_rejects_wrong_decision_type(v2_system):
    with pytest.raises(GroundedMessageError, match="ModelEligibilityDecision"):
        build_grounded_messages(
            v2_system,
            [{"role": "user", "content": "Describe the premium kettle."}],
            object(),
        )


def test_does_not_modify_the_customer_conversation(
    v2_system, valid_request
):
    question, eligibility = valid_request
    conversation = [{"role": "user", "content": question}]
    original = [message.copy() for message in conversation]

    build_grounded_messages(v2_system, conversation, eligibility)

    assert conversation == original


def test_rejects_empty_evidence_in_an_otherwise_eligible_decision(
    v2_system, valid_request
):
    question, eligibility = valid_request
    forged = replace(eligibility, evidence=())

    with pytest.raises(GroundedMessageError, match="evidence"):
        build_grounded_messages(
            v2_system,
            [{"role": "user", "content": question}],
            forged,
        )

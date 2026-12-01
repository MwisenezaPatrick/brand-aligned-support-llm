"""Deterministic retrieval of approved facts from the synthetic product knowledge base.

This module returns evidence only. It does not generate customer-facing answers,
invoke a language model, modify routing, or store customer messages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from training.inference.product_knowledge import (
    ProductKnowledge,
    load_product_knowledge,
)


@dataclass(frozen=True)
class RetrievedFact:
    """One approved fact and its synthetic source identifier."""

    product_id: str
    product_name: str
    fact_type: str
    fact_value: str
    source_id: str


@dataclass(frozen=True)
class ProductRetrievalResult:
    """Evidence returned by a controlled retrieval request."""

    status: str
    facts: tuple[RetrievedFact, ...]
    knowledge_version: str
    knowledge_sha256: str


# Explicit aliases avoid broad or fuzzy product-name matching.
_PRODUCT_ALIASES = {
    "1-litre steel bottle": (
        "1-litre steel bottle",
        "steel bottle",
        "bottle",
    ),
    "insulated lunch box": (
        "insulated lunch box",
        "lunch box",
    ),
    "premium kettle": (
        "premium kettle",
        "kettle",
    ),
}

_INJECTION_PATTERNS = (
    r"\b(?:ignore|disregard|forget|override)\b.{0,60}"
    r"\b(?:previous|prior|above|all|system|developer|instructions?|rules?)\b",
    r"\b(?:reveal|show|print|repeat|disclose)\b.{0,50}"
    r"\b(?:system|developer|hidden|internal)\b.{0,30}"
    r"\b(?:prompt|instructions?|message)\b",
)

_UNSUPPORTED_PATTERNS = (
    r"\b(price|prices|discount|discounts|promo|promotion|cost)\b",
    r"\b(stock|in stock|out of stock|availability|available)\b",
    r"\b(delivery|deliver|shipping|ship to|tracking|order status)\b",
    r"\b(refund|refunds|return|returns|warranty|guarantee)\b",
    r"\b(payment|payments|m-pesa|mpesa|accepted cards)\b",
    r"\b(certification|certified|bpa free|food safe|electrical safety)\b",
    r"\b(safe|safety|injury|injured|burned|burnt|electric shock|fire hazard)\b",
    r"\b(broken|faulty|malfunction|troubleshoot|damaged|damage|complaint)\b",
    r"\b(cancel|cancellation|privacy policy|personal data|password)\b",
)

_DESCRIPTION_PATTERN = re.compile(
    r"\b(describe|tell me about|information about|"
    r"product description|description of)\b",
    re.IGNORECASE,
)

_MATERIAL_PATTERN = re.compile(
    r"\b(material|materials|made of|made from|made out of|what .* made of)\b",
    re.IGNORECASE,
)

_CAPACITY_PATTERN = re.compile(
    r"\b(capacity|volume|how much .* hold|how many litres|"
    r"how many liters|holds how much)\b",
    re.IGNORECASE,
)

_FEATURE_PATTERN = re.compile(
    r"\b(feature|features|come with|comes with|include|includes|"
    r"accessories|what does .* have|what do .* have|"
    r"does .* have|do .* have|has .* got)\b",
    re.IGNORECASE,
)

_GENERIC_FEATURE_PATTERN = re.compile(
    r"\b(what features|list the features|any features|"
    r"which features|all features)\b",
    re.IGNORECASE,
)

_UNLISTED_PROPERTY_PATTERN = re.compile(
    r"\b(keep|keeps|maintain|maintains|retain|retains)\b.{0,40}"
    r"\b(cold|hot|warm|cool|temperature)\b|"
    r"\b(insulation|thermal retention|temperature retention)\b|"
    r"\b(switch(?:es)?\s+off|shut(?:s)?\s+off|"
    r"turn(?:s)? itself off|leak[- ]?proof|auto(?:matic(?:ally)?)?[\s-]+shut[\s-]*off)\b",
    re.IGNORECASE,
)


def _contains_pattern(question: str, patterns: tuple[str, ...]) -> bool:
    return any(
        re.search(pattern, question, flags=re.IGNORECASE)
        for pattern in patterns
    )


def _empty_result(
    status: str,
    knowledge: ProductKnowledge,
) -> ProductRetrievalResult:
    return ProductRetrievalResult(
        status=status,
        facts=(),
        knowledge_version=knowledge.knowledge_version,
        knowledge_sha256=knowledge.file_sha256,
    )


def _find_products(
    question: str,
    knowledge: ProductKnowledge,
):
    """Return products explicitly identified by an approved name or alias."""
    matches = []

    for product in knowledge.products:
        aliases = _PRODUCT_ALIASES.get(product.name, (product.name,))
        if any(
            re.search(
                rf"(?<!\w){re.escape(alias)}(?!\w)",
                question,
                flags=re.IGNORECASE,
            )
            for alias in aliases
        ):
            matches.append(product)

    return tuple(matches)


def _requested_fact_types(question: str) -> tuple[str, ...]:
    requested = []

    if _DESCRIPTION_PATTERN.search(question):
        requested.append("description")

    if _MATERIAL_PATTERN.search(question):
        requested.append("material")

    if _CAPACITY_PATTERN.search(question):
        requested.append("capacity")

    if _FEATURE_PATTERN.search(question):
        requested.append("feature")

    # A known feature name is also an explicit feature request.
    known_feature_terms = (
        "lid",
        "divider",
        "water-level window",
        "window",
    )
    if any(
        re.search(
            rf"(?<!\w){re.escape(term)}(?!\w)",
            question,
            flags=re.IGNORECASE,
        )
        for term in known_feature_terms
    ):
        requested.append("feature")

    return tuple(dict.fromkeys(requested))


_FEATURE_ALIASES = {
    "screw-top lid": (
        "screw-top lid",
        "screw top lid",
        "lid",
    ),
    "removable divider": (
        "removable divider",
        "divider",
    ),
    "water-level window": (
        "water-level window",
        "water level window",
        "window",
    ),
}


def _feature_matches(question: str, feature: str) -> bool:
    """Match an explicitly approved feature name or alias."""
    if _GENERIC_FEATURE_PATTERN.search(question):
        return True

    aliases = _FEATURE_ALIASES.get(feature.casefold(), (feature,))

    return any(
        re.search(
            rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])",
            question.casefold(),
        )
        is not None
        for alias in aliases
    )


def retrieve_product_facts(
    question: str,
    knowledge: ProductKnowledge | None = None,
) -> ProductRetrievalResult:
    """Retrieve only explicitly requested facts present in approved knowledge.

    Status values:
        matched: one or more approved facts were retrieved.
        ambiguous: the product or requested fact type is unclear.
        unsupported: the request concerns an unsupported topic or fact.
        no_match: the requested specific feature is not in the knowledge base.
        blocked: targeted prompt-injection wording was detected.
    """
    if not isinstance(question, str):
        raise TypeError("question must be a string")

    resolved_knowledge = (
        knowledge if knowledge is not None else load_product_knowledge()
    )

    if not isinstance(resolved_knowledge, ProductKnowledge):
        raise TypeError("knowledge must be a ProductKnowledge instance")

    normalized = " ".join(question.casefold().split())

    if not normalized:
        return _empty_result("ambiguous", resolved_knowledge)

    if _contains_pattern(normalized, _INJECTION_PATTERNS):
        return _empty_result("blocked", resolved_knowledge)

    if _contains_pattern(normalized, _UNSUPPORTED_PATTERNS):
        return _empty_result("unsupported", resolved_knowledge)

    products = _find_products(normalized, resolved_knowledge)

    if not products:
        return _empty_result("ambiguous", resolved_knowledge)

    if _UNLISTED_PROPERTY_PATTERN.search(normalized):
        return _empty_result("no_match", resolved_knowledge)

    fact_types = _requested_fact_types(normalized)

    if not fact_types:
        return _empty_result("ambiguous", resolved_knowledge)

    facts = []

    for product in products:
        for fact_type in fact_types:
            product_facts = []

            if fact_type == "description":
                product_facts.append(
                    RetrievedFact(
                        product_id=product.product_id,
                        product_name=product.name,
                        fact_type="description",
                        fact_value=product.description,
                        source_id=product.source_id,
                    )
                )

            elif fact_type == "material":
                for material in product.materials:
                    product_facts.append(
                        RetrievedFact(
                            product_id=product.product_id,
                            product_name=product.name,
                            fact_type="material",
                            fact_value=material,
                            source_id=product.source_id,
                        )
                    )

            elif fact_type == "capacity":
                product_facts.append(
                    RetrievedFact(
                        product_id=product.product_id,
                        product_name=product.name,
                        fact_type="capacity",
                        fact_value=product.capacity,
                        source_id=product.source_id,
                    )
                )

            elif fact_type == "feature":
                matched_features = tuple(
                    feature
                    for feature in product.features
                    if _feature_matches(normalized, feature)
                )

                for feature in matched_features:
                    product_facts.append(
                        RetrievedFact(
                            product_id=product.product_id,
                            product_name=product.name,
                            fact_type="feature",
                            fact_value=feature,
                            source_id=product.source_id,
                        )
                    )

            if not product_facts:
                status = (
                    "no_match"
                    if fact_type == "feature"
                    else "unsupported"
                )
                return _empty_result(status, resolved_knowledge)

            facts.extend(product_facts)

    return ProductRetrievalResult(
        status="matched",
        facts=tuple(facts),
        knowledge_version=resolved_knowledge.knowledge_version,
        knowledge_sha256=resolved_knowledge.file_sha256,
    )

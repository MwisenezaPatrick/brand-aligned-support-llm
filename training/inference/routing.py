"""Conservative, rules-based support routing.

This module is standalone and does not invoke the live model pipeline.
Unclear support requests are marked ambiguous.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .brand import Profile, escalation_sentence, required_teams


@dataclass(frozen=True)
class RoutingDecision:
    """Result of classifying a customer message."""

    status: str
    topics: tuple[str, ...] = ()
    team_keys: tuple[str, ...] = ()
    response: str | None = None


_TOPIC_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "prices_and_discounts",
        (
            r"\b(price|prices|cost|costs|how much|discount|discounts|"
            r"special offer|promo code|promotion)\b",
        ),
    ),
    (
        "stock_and_availability",
        (
            r"\b(in stock|out of stock|available|availability|"
            r"stock level|restock|back in stock)\b",
        ),
    ),
    (
        "delivery_dates_and_areas",
        (
            r"\b(deliver|delivery|shipping|ship to|delivery area|"
            r"delivery date|when will .* arrive|when\b.*\bwill\b.*\barrive)\b",
        ),
    ),
    (
        "order_status",
        (
            r"\b(order status|track my order|tracking number|"
            r"where is my order|has my order shipped|"
            r"order tracking)\b",
        ),
    ),
    (
        "order_cancellation",
        (
            r"\b(cancel|cancellation|call off)\b.*\b(order|purchase)\b|"
            r"\b(cancel my order|cancel the order|cancel an order)\b",
        ),
    ),
    (
        "warranty",
        (
            r"\b(warranty|guarantee|warranty period|"
            r"warranty claim)\b",
        ),
    ),
    (
        "refunds_and_returns",
        (
            r"\b(refund|refunds|return|returns|returning|"
            r"money back|exchange an item|exchange my item)\b",
        ),
    ),
    (
        "opening_hours_and_contact",
        (
            r"\b(opening hours|business hours|closing time|"
            r"when are you open|when do you close|phone number|"
            r"contact details|contact number|store address)\b",
        ),
    ),
    (
        "privacy_and_data_requests",
        (
            r"\b(delete my data|remove my data|personal data|"
            r"privacy policy|data request|data access request|"
            r"personal information)\b",
        ),
    ),
    (
        "email_and_account_changes",
        (
            r"\b(change|update|correct|replace)\b.*\b(email|"
            r"email address|account details|account information)\b|"
            r"\b(new email address|change my email)\b",
        ),
    ),
    (
        "password_and_login",
        (
            r"\b(password|reset my password|forgot password|"
            r"login|log in|sign in|cannot access my account|"
            r"can't access my account)\b",
        ),
    ),
    (
        "payment_methods",
        (
            r"\b(payment method|payment methods|how can i pay|"
            r"ways to pay|accepted cards|pay by|payment options)\b",
        ),
    ),
    (
        "product_features_and_care",
        (
            r"\b(lid|capacity|material|dimensions|size|colour|color|"
            r"weight|dishwasher|microwave|care instructions|"
            r"what is it made of|comes with|included accessories)\b",
        ),
    ),
    (
        "troubleshooting_and_faults",
        (
            r"\b(not working|doesn't work|does not work|broken|"
            r"faulty|malfunction|troubleshoot|troubleshooting|"
            r"stopped working|not turning on|leaking|damaged|"
            r"damage|arrived damaged)\b",
        ),
    ),
    (
        "safety_certifications",
        (
            r"\b(safety certification|certified safe|safety standard|"
            r"certification|food safe|bpa free|electrical safety|"
            r"safe to use|is it safe|is .* safe)\b",
        ),
    ),
    (
        "product_not_in_catalogue",
        (
            r"\b(not in your catalogue|not listed in your catalogue|"
            r"not in your catalog|not listed in your catalog|"
            r"do you sell .* not listed)\b",
        ),
    ),
    (
        "safety_and_injury",
        (
            r"\b(injured|injury|burned|burnt|electric shock|"
            r"caught fire|fire hazard|caused an injury|"
            r"unsafe to use)\b",
        ),
    ),
    (
        "complaints_about_staff_or_repeated_problems",
        (
            r"\b(complain about staff|staff member was rude|"
            r"employee was rude|repeated problem|"
            r"problem keeps happening|escalate my complaint|"
            r"make a formal complaint)\b",
        ),
    ),
)


# These patterns prevent a clearly negated action from being interpreted
# as a request to perform that action. Such messages remain ambiguous.
_NEGATED_TOPIC_PATTERNS: dict[str, tuple[str, ...]] = {
    "refunds_and_returns": (
        r"\b(?:i\s+)?(?:do not|don't|dont|never)\s+"
        r"(?:want|need|wish|intend)\s+(?:to\s+)?"
        r"(?:get\s+)?(?:a\s+)?refund\b",
        r"\b(?:i\s+)?(?:do not|don't|dont|never)\s+"
        r"(?:want|need|wish|intend)\s+to\s+return\b",
    ),
    "order_cancellation": (
        r"\b(?:i\s+)?(?:do not|don't|dont|never)\s+"
        r"(?:want|need|wish|intend)\s+to\s+cancel\b",
    ),
}


_SUPPORT_SIGNAL = re.compile(
    r"\b(order|purchase|delivery|refund|return|payment|account|"
    r"product|item|warranty|store|website|support|help|problem|"
    r"issue|broken|damaged|complaint)\b",
    re.IGNORECASE,
)


_COURTESY_ONLY = re.compile(
    r"^(?:hi|hello|hey|good morning|good afternoon|good evening|"
    r"thank you|thanks|thank you so much|thanks so much|"
    r"thank you for your help|thanks for your help)[.! ]*$",
    re.IGNORECASE,
)


def classify_message(message: str, profile: Profile) -> RoutingDecision:
    """Classify a message conservatively using explicit phrase patterns.

    Returns:
        routed: one or more clear, non-negated topics were detected.
        ambiguous: support-related language was detected without a
            clear actionable topic, including recognized negations.
        ordinary: no clear support-related signal was detected.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a string")

    normalized = message.strip()
    if not normalized:
        return RoutingDecision(status="ordinary")

    if _COURTESY_ONLY.fullmatch(normalized):
        return RoutingDecision(status="ordinary")

    detected_topics: list[str] = []

    for topic, patterns in _TOPIC_PATTERNS:
        if topic not in profile.routing:
            continue

        is_negated = any(
            re.search(pattern, normalized, flags=re.IGNORECASE)
            for pattern in _NEGATED_TOPIC_PATTERNS.get(topic, ())
        )
        if is_negated:
            continue

        if any(
            re.search(pattern, normalized, flags=re.IGNORECASE)
            for pattern in patterns
        ):
            detected_topics.append(topic)

    if detected_topics:
        topics = tuple(detected_topics)
        teams = tuple(required_teams(profile, topics))
        return RoutingDecision(
            status="routed",
            topics=topics,
            team_keys=teams,
            response=escalation_sentence(profile, topics),
        )

    if _SUPPORT_SIGNAL.search(normalized):
        return RoutingDecision(status="ambiguous")

    return RoutingDecision(status="ordinary")

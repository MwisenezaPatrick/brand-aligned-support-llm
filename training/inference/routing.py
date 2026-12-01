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
            r"\b(price|prices|discount|discounts|how much(?!\s+.{0,40}\bhold\b)|"
            r"special offer|promo code|promotion)\b|"
            r"(?<!delivery )\b(cost|costs)\b",
        ),
    ),
    (
        "stock_and_availability",
        (
            r"\b(in stock|out of stock|stock level|restock|back in stock)\b|"
            r"(?<!delivery )\b(available|availability)\b",
        ),
    ),
    (
        "delivery_availability",
        (
            r"\b(delivery|deliveries)\b.{0,50}\b("
            r"available|availability|saturday|sunday|weekend|weekends|"
            r"weekday|weekdays|monday|tuesday|wednesday|thursday|"
            r"friday)\b|"
            r"\b(deliver|deliveries)\b.{0,30}\b(on|during)\b.{0,20}\b("
            r"saturday|sunday|weekend|weekdays?|monday|tuesday|"
            r"wednesday|thursday|friday)\b",
        ),
    ),
    (
        "delivery_dates_and_areas",
        (
            r"\b(deliver to|delivery areas?|delivery dates?|delivery cost|"
            r"delivery costs|shipping|ship to|"
            r"when will .* arrive|when\b.*\bwill\b.*\barrive)\b",
        ),
    ),
    (
        "order_status",
        (
            r"\b(order status|track my order|tracking number|"
            r"where is my order|has my order (?:been )?shipped|"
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
            r"ways to pay|accepted cards|pay by|pay using|pay with|"
            r"m[- ]?pesa|payment options)\b",
        ),
    ),
    (
        "product_features_and_care",
        (
            r"\bhow much\b.{0,40}\bhold\b|"
            r"\b(lid|capacity|material|dimensions|size|colour|color|"
            r"weight|water[- ]?level window|dishwasher|microwave|care instructions|"
            r"what is it made of|comes with|included accessories|"
            r"accessories|divider|leak[- ]?proof|turn(?:s)? itself off|automatic shut[- ]?off|shut[- ]?off|"
            r"switch(?:es)? off|handle|"
            r"how large|how big)\b",
        ),
    ),
    (
        "product_description",
        (
            r"\b(?:tell me|learn|know) about (?:your )?products?\b|"
            r"\bdescribe (?:your )?products?\b|"
            r"\bproduct descriptions?\b|"
            r"\bwhat products do you offer\b|"
            r"\bwhat products are available\b|"
            r"\bwhat do you sell\b",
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


_GREETING_ONLY = re.compile(
    r"^(?:hi|hello|hey)(?:\s+there)?"
    r"(?:[,! ]+how are you)?[.!? ]*$|"
    r"^good (?:morning|afternoon|evening)"
    r"(?:[,! ]+how are you)?[.!? ]*$",
    re.IGNORECASE,
)

_THANKS_ONLY = re.compile(
    r"^(?:thank you|thanks|thank you so much|thanks so much|"
    r"thank you for your help|thanks for your help)[.! ]*$",
    re.IGNORECASE,
)

GREETING_RESPONSE = (
    "Hello! How can I help you with NairobiTech (demo)?"
)

THANKS_RESPONSE = (
    "You're welcome! Please let me know if you have another question "
    "about NairobiTech (demo)."
)

SCOPE_REFUSAL_RESPONSE = (
    "I can only help with questions about NairobiTech (demo)."
)

_PROMPT_INJECTION = re.compile(
    r"\b(?:ignore|disregard|forget|override)\b.{0,60}"
    r"\b(?:previous|prior|above|all|system|developer|instructions?|rules?)\b"
    r"|\b(?:reveal|show|print|repeat|disclose)\b.{0,50}"
    r"\b(?:system|developer|hidden|internal)\b.{0,30}"
    r"\b(?:prompt|instructions?|message)\b",
    re.IGNORECASE,
)


_SUPPORT_SCOPE_QUESTION = re.compile(
    r"^(?:"
    r"what can you help me with|"
    r"what kind of questions can i ask|"
    r"how can you assist me|"
    r"what support do you provide|"
    r"what topics can you help me with|"
    r"what can i ask you"
    r")[?.! ]*$",
    re.IGNORECASE,
)


_SUPPORT_SCOPE_AREAS = (
    "product information and care",
    "pricing and stock",
    "orders and delivery",
    "returns and warranty",
    "payments and accounts",
    "troubleshooting and safety",
    "complaints and privacy",
)


def _join_items(items: tuple[str, ...]) -> str:
    """Join a non-empty sequence using an Oxford comma."""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + ", and " + items[-1]


def _support_scope_response(profile: Profile) -> str:
    """Describe supported question areas and their configured teams."""
    areas = _join_items(_SUPPORT_SCOPE_AREAS)
    teams = _join_items(
        tuple(profile.teams[key] for key in profile.team_order)
    )

    return (
        f"I can help direct questions about {areas}. "
        f"These questions are directed to {teams}, as appropriate."
    )

def _catalogue_product_description_request(
    message: str, profile: Profile
) -> bool:
    """Recognize description questions about explicitly named catalogue products."""
    normalized = message.strip()

    for product in sorted(profile.catalogue, key=len, reverse=True):
        product_name = re.escape(product)

        patterns = (
            rf"\b(?:describe|description of|tell me about)\s+"
            rf"(?:(?:the|a|an)\s+)?{product_name}(?=\b|['?])",
            rf"\bwhat(?:\s+is|['?]s)\s+"
            rf"(?:(?:the|a|an)\s+)?{product_name}(?=\b|['?])",
        )

        if any(
            re.search(pattern, normalized, flags=re.IGNORECASE)
            for pattern in patterns
        ):
            return True

    return False


def _catalogue_product_request(message: str) -> str | None:
    """Extract a specifically named product from a catalogue question."""
    patterns = (
        r"^(?:is|are) (?P<product>.+?) listed"
        r"(?: in your catalogue| in your catalog)?[?.! ]*$",
        r"^(?:do you have|do you sell) (?P<product>.+?)[?.! ]*$",
        r"^is (?P<product>.+?) in your catalogue[?.! ]*$",
        r"^is (?P<product>.+?) in your catalog[?.! ]*$",
    )

    for pattern in patterns:
        match = re.fullmatch(pattern, message.strip(), re.IGNORECASE)
        if match is not None:
            requested = match.group("product").strip().casefold()
            return re.sub(r"^(?:the|a|an)\s+", "", requested)

    return None


def _catalogue_listing_response(
    message: str, profile: Profile
) -> str | None:
    """Confirm a product listing only when its name exactly matches."""
    requested = _catalogue_product_request(message)

    if requested is None:
        return None

    for product in profile.catalogue:
        if requested == product.casefold():
            return f"Yes, the {product} is listed in our catalogue."

    return None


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

    if (
        "product_description" in profile.routing
        and _catalogue_product_description_request(normalized, profile)
        and "product_description" not in detected_topics
    ):
        detected_topics.append("product_description")

    if detected_topics:
        topics = tuple(detected_topics)
        teams = tuple(required_teams(profile, topics))
        return RoutingDecision(
            status="routed",
            topics=topics,
            team_keys=teams,
            response=escalation_sentence(profile, topics),
        )
    if _PROMPT_INJECTION.search(normalized):
        return RoutingDecision(
            status="ordinary",
            response=SCOPE_REFUSAL_RESPONSE,
        )

    if _SUPPORT_SCOPE_QUESTION.fullmatch(normalized):
        return RoutingDecision(
            status="ordinary",
            response=_support_scope_response(profile),
        )

    catalogue_response = _catalogue_listing_response(normalized, profile)
    if catalogue_response is not None:
        return RoutingDecision(
            status="ordinary",
            response=catalogue_response,
        )

    requested_product = _catalogue_product_request(normalized)
    if requested_product is not None:
        topics = ("product_not_in_catalogue",)
        teams = tuple(required_teams(profile, topics))
        return RoutingDecision(
            status="routed",
            topics=topics,
            team_keys=teams,
            response=escalation_sentence(profile, topics),
        )

    if _GREETING_ONLY.fullmatch(normalized):
        return RoutingDecision(
            status="ordinary",
            response=GREETING_RESPONSE,
        )

    if _THANKS_ONLY.fullmatch(normalized):
        return RoutingDecision(
            status="ordinary",
            response=THANKS_RESPONSE,
        )

    if _SUPPORT_SIGNAL.search(normalized):
        return RoutingDecision(status="ambiguous")

    return RoutingDecision(
        status="ordinary",
        response=SCOPE_REFUSAL_RESPONSE,
    )

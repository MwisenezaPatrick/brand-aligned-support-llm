"""Strict loader and validation for the synthetic product knowledge base.

This module reads local JSON and the existing local brand profile.
It makes no network calls and does not invoke a language model.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from training.inference.brand import DEFAULT_PROFILE_PATH, load_profile

DEFAULT_KNOWLEDGE_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "product_knowledge.json"
)

TOP_LEVEL_KEYS = frozenset(
    {"knowledge_version", "synthetic", "notice", "products"}
)
PRODUCT_KEYS = frozenset(
    {
        "product_id",
        "name",
        "description",
        "materials",
        "capacity",
        "features",
        "source_id",
    }
)

VERSION_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
PRODUCT_ID_PATTERN = re.compile(r"SYN-PROD-[0-9]{3}")


class ProductKnowledgeError(ValueError):
    """The product knowledge file is missing, malformed, or inconsistent."""


class _DuplicateKeyError(ValueError):
    """A JSON object contains a duplicate key."""


@dataclass(frozen=True)
class ProductFact:
    product_id: str
    name: str
    description: str
    materials: tuple[str, ...]
    capacity: str
    features: tuple[str, ...]
    source_id: str


@dataclass(frozen=True)
class ProductKnowledge:
    knowledge_version: str
    products: tuple[ProductFact, ...]
    file_sha256: str


def _object_without_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _exact_keys(mapping: dict, required: frozenset[str], where: str) -> None:
    unexpected = sorted(str(key) for key in set(mapping) - required)
    if unexpected:
        raise ProductKnowledgeError(
            f"unexpected key(s) in {where}: {unexpected}"
        )

    missing = sorted(required - set(mapping))
    if missing:
        raise ProductKnowledgeError(
            f"missing key(s) in {where}: {missing}"
        )


def _check_text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProductKnowledgeError(f"{where} must be non-empty text")
    if value != value.strip():
        raise ProductKnowledgeError(
            f"{where} must not have leading or trailing whitespace"
        )
    return value


def _check_text_list(value: Any, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ProductKnowledgeError(f"{where} must be a non-empty list")

    items = tuple(_check_text(item, f"{where} entry") for item in value)

    if len(set(items)) != len(items):
        raise ProductKnowledgeError(f"{where} must not contain duplicates")

    return items


def _check_product(value: Any, index: int, catalogue: tuple[str, ...]) -> ProductFact:
    where = f"products[{index}]"

    if not isinstance(value, dict):
        raise ProductKnowledgeError(f"{where} must be an object")

    _exact_keys(value, PRODUCT_KEYS, where)

    product_id = _check_text(value["product_id"], f"{where}.product_id")
    if not PRODUCT_ID_PATTERN.fullmatch(product_id):
        raise ProductKnowledgeError(
            f"{where}.product_id must match SYN-PROD-NNN"
        )

    name = _check_text(value["name"], f"{where}.name")
    if name not in catalogue:
        raise ProductKnowledgeError(
            f"{where}.name is not present in the brand catalogue: {name!r}"
        )

    description = _check_text(value["description"], f"{where}.description")
    materials = _check_text_list(value["materials"], f"{where}.materials")
    capacity = _check_text(value["capacity"], f"{where}.capacity")
    features = _check_text_list(value["features"], f"{where}.features")
    source_id = _check_text(value["source_id"], f"{where}.source_id")

    if source_id != product_id:
        raise ProductKnowledgeError(
            f"{where}.source_id must match product_id for this synthetic dataset"
        )

    return ProductFact(
        product_id=product_id,
        name=name,
        description=description,
        materials=materials,
        capacity=capacity,
        features=features,
        source_id=source_id,
    )


def load_product_knowledge(
    path: Path = DEFAULT_KNOWLEDGE_PATH,
    profile_path: Path = DEFAULT_PROFILE_PATH,
) -> ProductKnowledge:
    """Read and validate the local product knowledge JSON file."""
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise ProductKnowledgeError(
            f"cannot read product knowledge file: {exc.strerror or exc}"
        ) from exc

    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ProductKnowledgeError(
            "product knowledge file is not valid UTF-8"
        ) from exc

    try:
        data = json.loads(
            text,
            object_pairs_hook=_object_without_duplicate_keys,
        )
    except _DuplicateKeyError as exc:
        raise ProductKnowledgeError(str(exc)) from exc
    except json.JSONDecodeError as exc:
        raise ProductKnowledgeError(
            f"product knowledge file is not valid JSON: {exc.msg} at line {exc.lineno}"
        ) from exc

    if not isinstance(data, dict):
        raise ProductKnowledgeError(
            "product knowledge must be an object at the top level"
        )

    _exact_keys(data, TOP_LEVEL_KEYS, "top level")

    version = data["knowledge_version"]
    if not isinstance(version, str) or not VERSION_PATTERN.fullmatch(version):
        raise ProductKnowledgeError(
            "knowledge_version must contain lowercase letters, digits, and single hyphens"
        )

    if data["synthetic"] is not True:
        raise ProductKnowledgeError("synthetic must be the boolean true")

    notice = _check_text(data["notice"], "notice").lower()
    if "fictional" not in notice or "not real" not in notice:
        raise ProductKnowledgeError(
            "notice must identify the specifications as fictional and not real"
        )

    records = data["products"]
    if not isinstance(records, list) or not records:
        raise ProductKnowledgeError("products must be a non-empty list")

    profile = load_profile(profile_path)
    products = tuple(
        _check_product(record, index, profile.catalogue)
        for index, record in enumerate(records)
    )

    product_ids = [product.product_id for product in products]
    if len(set(product_ids)) != len(product_ids):
        raise ProductKnowledgeError("product IDs must be unique")

    product_names = [product.name for product in products]
    if len(set(product_names)) != len(product_names):
        raise ProductKnowledgeError("product names must be unique")

    return ProductKnowledge(
        knowledge_version=version,
        products=products,
        file_sha256=hashlib.sha256(raw).hexdigest(),
    )

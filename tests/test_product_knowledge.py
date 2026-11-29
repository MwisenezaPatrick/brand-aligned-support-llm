"""Tests for strict loading of the synthetic product knowledge base."""

import copy
import hashlib
import json

import pytest

from training.inference.product_knowledge import (
    DEFAULT_KNOWLEDGE_PATH,
    ProductKnowledgeError,
    load_product_knowledge,
)

KNOWLEDGE_TEXT = DEFAULT_KNOWLEDGE_PATH.read_text(encoding="utf-8-sig")


def knowledge_data():
    return copy.deepcopy(json.loads(KNOWLEDGE_TEXT))


def write_json(tmp_path, data):
    path = tmp_path / "product_knowledge.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def refuse(tmp_path, match, data=None, text=None):
    path = tmp_path / "product_knowledge.json"
    if text is not None:
        path.write_text(text, encoding="utf-8")
    else:
        path = write_json(tmp_path, data)

    with pytest.raises(ProductKnowledgeError, match=match):
        load_product_knowledge(path)


def test_committed_knowledge_loads_with_three_approved_products():
    knowledge = load_product_knowledge()

    assert knowledge.knowledge_version == "product-knowledge-v1"
    assert len(knowledge.products) == 3
    assert [item.name for item in knowledge.products] == [
        "1-litre steel bottle",
        "insulated lunch box",
        "premium kettle",
    ]


def test_knowledge_hash_is_sha256_of_raw_file_bytes():
    knowledge = load_product_knowledge()

    assert knowledge.file_sha256 == hashlib.sha256(
        DEFAULT_KNOWLEDGE_PATH.read_bytes()
    ).hexdigest()


def test_product_facts_are_immutable_tuples():
    knowledge = load_product_knowledge()

    bottle = knowledge.products[0]
    assert bottle.materials == ("stainless steel",)
    assert bottle.capacity == "1 litre"
    assert bottle.features == ("screw-top lid",)
    assert bottle.source_id == bottle.product_id


def test_utf8_bom_and_crlf_are_accepted(tmp_path):
    path = tmp_path / "product_knowledge.json"
    text = json.dumps(knowledge_data(), ensure_ascii=False, indent=2)
    path.write_bytes(
        b"\xef\xbb\xbf" + text.replace("\n", "\r\n").encode("utf-8")
    )

    assert len(load_product_knowledge(path).products) == 3


def test_malformed_json_reports_a_line_number(tmp_path):
    refuse(
        tmp_path,
        r"not valid JSON.*at line \d+",
        text='{\n  "products": [\n',
    )


def test_duplicate_json_key_is_refused(tmp_path):
    refuse(
        tmp_path,
        "duplicate JSON key",
        text='{"knowledge_version":"one","knowledge_version":"two"}',
    )


def test_non_utf8_file_is_refused(tmp_path):
    path = tmp_path / "product_knowledge.json"
    path.write_bytes(b"\xff\xfe\x00bad")

    with pytest.raises(ProductKnowledgeError, match="not valid UTF-8"):
        load_product_knowledge(path)


def test_top_level_list_is_refused(tmp_path):
    refuse(tmp_path, "must be an object at the top level", text="[]")


@pytest.mark.parametrize(
    "key",
    ["knowledge_version", "synthetic", "notice", "products"],
)
def test_missing_top_level_key_is_refused(tmp_path, key):
    data = knowledge_data()
    del data[key]

    refuse(tmp_path, r"missing key\(s\) in top level", data=data)


def test_unexpected_top_level_key_is_refused(tmp_path):
    data = knowledge_data()
    data["extra"] = "not allowed"

    refuse(tmp_path, r"unexpected key\(s\) in top level", data=data)


def test_synthetic_must_be_boolean_true(tmp_path):
    data = knowledge_data()
    data["synthetic"] = "true"

    refuse(tmp_path, "synthetic must be the boolean true", data=data)


def test_notice_must_identify_fictional_data(tmp_path):
    data = knowledge_data()
    data["notice"] = "These are approved product specifications."

    refuse(tmp_path, "fictional and not real", data=data)


def test_empty_products_are_refused(tmp_path):
    data = knowledge_data()
    data["products"] = []

    refuse(tmp_path, "products must be a non-empty list", data=data)


@pytest.mark.parametrize(
    "key",
    [
        "product_id",
        "name",
        "description",
        "materials",
        "capacity",
        "features",
        "source_id",
    ],
)
def test_missing_product_field_is_refused(tmp_path, key):
    data = knowledge_data()
    del data["products"][0][key]

    refuse(tmp_path, r"missing key\(s\) in products\[0\]", data=data)


def test_unexpected_product_field_is_refused(tmp_path):
    data = knowledge_data()
    data["products"][0]["price"] = "KES 1000"

    refuse(tmp_path, r"unexpected key\(s\) in products\[0\]", data=data)


def test_product_name_must_exist_in_brand_catalogue(tmp_path):
    data = knowledge_data()
    data["products"][0]["name"] = "unlisted fictional gadget"

    refuse(tmp_path, "not present in the brand catalogue", data=data)


def test_duplicate_product_id_is_refused(tmp_path):
    data = knowledge_data()
    data["products"][1]["product_id"] = data["products"][0]["product_id"]
    data["products"][1]["source_id"] = data["products"][1]["product_id"]

    refuse(tmp_path, "product IDs must be unique", data=data)


def test_duplicate_product_name_is_refused(tmp_path):
    data = knowledge_data()
    data["products"][1]["name"] = data["products"][0]["name"]

    refuse(tmp_path, "product names must be unique", data=data)


def test_source_id_must_match_product_id(tmp_path):
    data = knowledge_data()
    data["products"][0]["source_id"] = "UNVERIFIED-SOURCE"

    refuse(tmp_path, "source_id must match product_id", data=data)


def test_materials_must_be_a_non_empty_list(tmp_path):
    data = knowledge_data()
    data["products"][0]["materials"] = []

    refuse(tmp_path, r"products\[0\]\.materials must be a non-empty list", data=data)


def test_duplicate_features_are_refused(tmp_path):
    data = knowledge_data()
    data["products"][0]["features"] = ["screw-top lid", "screw-top lid"]

    refuse(tmp_path, r"products\[0\]\.features must not contain duplicates", data=data)

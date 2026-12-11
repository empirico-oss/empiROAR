"""Unit tests for canonical case identity helpers."""

from __future__ import annotations

from empiroar.testkit.dagster.utils import canonical_case_id, case_id_from_tags


def test_canonical_case_id_prefers_case_name() -> None:
    assert canonical_case_id("sample_case", {"suite": "legacy-suite"}) == (
        "sample_case"
    )


def test_canonical_case_id_falls_back_to_labels_case() -> None:
    assert canonical_case_id("", {"case": "from-label"}) == "from-label"


def test_canonical_case_id_falls_back_to_labels_suite() -> None:
    assert canonical_case_id("", {"suite": "from-suite"}) == "from-suite"


def test_canonical_case_id_returns_empty_when_unset() -> None:
    assert canonical_case_id("", {}) == ""
    assert canonical_case_id("", None) == ""


def test_case_id_from_tags_prefers_case_id_key() -> None:
    tags = {"case_id": "primary", "case": "secondary", "suite": "tertiary"}
    assert case_id_from_tags(tags) == "primary"


def test_case_id_from_tags_falls_back_to_case_then_suite() -> None:
    assert case_id_from_tags({"case": "from-case"}) == "from-case"
    assert case_id_from_tags({"suite": "from-suite"}) == "from-suite"


def test_case_id_from_tags_returns_none_when_absent() -> None:
    assert case_id_from_tags({}) is None
    assert case_id_from_tags({"commit": "abc"}) is None

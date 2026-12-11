"""Shared fixtures for the simulation wrapper tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

RESULT_DOCUMENT = Path(__file__).with_name("simulate_cohort_result.json")


@pytest.fixture
def result_document() -> str:
    """A captured ``simulate_cohort_to_roar`` result document, as text.

    Captured from a real run rather than hand-written, so the parsing tests are
    pinned against a shape the Rust side actually produced. A field the result
    struct renames makes this file stale, which the end-to-end test catches.
    """
    return RESULT_DOCUMENT.read_text(encoding="utf-8")


@pytest.fixture
def result_fields(result_document: str) -> dict[str, object]:
    """The same document, decoded."""
    decoded = json.loads(result_document)
    assert isinstance(decoded, dict)
    return decoded

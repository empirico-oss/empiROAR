from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone


def now_iso_utc() -> str:
    return datetime.now(tz=timezone.utc).isoformat(timespec="microseconds")


def canonical_case_id(case_name: str, labels: Mapping[str, str] | None = None) -> str:
    """Return the canonical case identity for history store queries.

    ``TestCase.name`` is authoritative. ``labels["case"]`` is an optional mirror
    used for search tags; ``labels["suite"]`` is legacy and only consulted when
    neither name nor ``case`` is available.
    """
    if case_name:
        return case_name
    if labels:
        if case := labels.get("case"):
            return case
        if suite := labels.get("suite"):
            return suite
    return ""


def case_id_from_tags(tags: Mapping[str, str]) -> str | None:
    """Extract canonical ``case_id`` from Dagster run or asset tags."""
    for key in ("case_id", "case", "suite"):
        value = tags.get(key)
        if value:
            return str(value)
    return None

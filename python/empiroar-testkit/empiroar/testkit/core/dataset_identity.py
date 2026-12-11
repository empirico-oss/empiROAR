"""Validation shared by dataset identity model boundaries."""

from __future__ import annotations


def validate_dataset_identity_segment(value: str, *, field: str) -> str:
    """Return a safe catalog identity segment or raise an actionable error."""
    segment = value.strip()
    if not segment or segment in {".", ".."} or "/" in segment or "\\" in segment:
        raise ValueError(
            f"dataset {field} {value!r} must be a safe non-empty path segment "
            "without '/', '\\', '.', or '..'"
        )
    return segment


def dataset_env_var(dataset_id: str) -> str:
    """Return the auto-derived env var name for a catalog dataset id."""
    return f"TESTKIT_DATASETS__{dataset_id.upper()}"

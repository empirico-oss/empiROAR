"""Tests for the project resolution in ``scripts/run_local.py``."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_local.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_local_script", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("project", "env", "expected"),
    [
        (
            "flag-project",
            {"GCP_PROJECT": "aou", "GOOGLE_CLOUD_PROJECT": "adc"},
            "flag-project",
        ),
        (None, {"GCP_PROJECT": "aou", "GOOGLE_CLOUD_PROJECT": "adc"}, "aou"),
        (None, {"GOOGLE_CLOUD_PROJECT": "adc"}, "adc"),
    ],
)
def test_resolve_project_id_priority(
    project: str | None, env: dict[str, str], expected: str
) -> None:
    script = _load_script()

    assert script.resolve_project_id(project, env) == expected


def test_resolve_project_id_requires_a_project() -> None:
    script = _load_script()

    with pytest.raises(ValueError, match="--project"):
        script.resolve_project_id(None, {})

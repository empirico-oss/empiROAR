"""Guardrails against LICENSE copies drifting from the root LICENSE.

Each publishable Python/PyO3 package ships its own `LICENSE` file (PEP 639
`license-files` and hatchling sdists both reject symlinks and `..`-relative
paths), so the copies must be kept byte-identical to the root by hand.
"""

from __future__ import annotations

from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]

_LICENSE_COPY_DIRS = (
    "crates/pyo3-empiroar",
    "crates/pyo3-empiroar-simulation",
    "python/empiroar-testkit",
)


@pytest.mark.parametrize("package_dir", _LICENSE_COPY_DIRS)
def test_license_copy_matches_root(package_dir: str) -> None:
    root_license = (_REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    copy_license = (_REPO_ROOT / package_dir / "LICENSE").read_text(encoding="utf-8")

    assert copy_license == root_license

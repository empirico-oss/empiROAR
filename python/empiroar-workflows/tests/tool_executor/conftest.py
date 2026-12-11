"""Autouse fixtures for the tool-executor test package.

The coordinator paces polling passes through the module ``_sleep`` seam.
Collapsing that wait here keeps it package-local: other workflow tests keep
their own timing.
"""

from __future__ import annotations

import pytest

import empiroar.workflows.executors as executors_module


@pytest.fixture(autouse=True)
def _instant_between_pass_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Collapse the coordinator's between-pass poll waits to zero time.

    The coordinator paces its polling passes through the module ``_sleep``
    seam, and the module default interval is five seconds -- one full wait
    per pass in every test whose scripted steps do not terminate on their
    first poll, dominating the suite's wall time without exercising any
    additional logic. Tests that assert the pacing itself install their own
    ``_sleep`` patch over this one and keep recording real intervals.
    """
    monkeypatch.setattr(executors_module, "_sleep", lambda seconds: None)

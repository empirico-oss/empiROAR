"""CLI parsing tests for bulk run promotion."""

from __future__ import annotations

import pytest

from empiroar.testkit.cli import app


def test_promote_run_accepts_run_module_roots_and_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received: list[object] = []
    monkeypatch.setattr(app, "cmd_promote_run", lambda args: received.append(args) or 0)

    assert (
        app.run_cli(
            [
                "promote-run",
                "--run",
                "run-123",
                "--module",
                "example.definitions",
                "--storage-root",
                "memory://storage",
                "--history-store-root",
                "memory://history",
                "--json",
            ]
        )
        == 0
    )
    command = received[0]
    assert command.run == "run-123"  # type: ignore[attr-defined]
    assert command.module == "example.definitions"  # type: ignore[attr-defined]
    assert str(command.storage_root) == "memory://storage"  # type: ignore[attr-defined]
    assert str(command.history_store_root) == "memory://history"  # type: ignore[attr-defined]
    assert command.emit_json is True  # type: ignore[attr-defined]

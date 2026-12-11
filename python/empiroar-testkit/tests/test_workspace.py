"""Tests for framework-owned Dagster workspace materialization."""

from __future__ import annotations

import subprocess
from pathlib import Path

from upath import UPath

import pytest

from empiroar.testkit.dagster.workspace import (
    materialize_dagster_config,
    materialize_workspace,
)
from empiroar.testkit.settings import (
    DAGSTER_CONFIG_CONTENT,
    WORKSPACE_CONTENT,
    WORKSPACE_FILENAME,
)


def test_materialize_workspace_writes_expected_content(tmp_path: Path) -> None:
    path = materialize_workspace(cache_dir=tmp_path)
    assert path == tmp_path / WORKSPACE_FILENAME
    assert path.read_text(encoding="utf-8") == WORKSPACE_CONTENT


def test_materialize_workspace_is_idempotent(tmp_path: Path) -> None:
    first = materialize_workspace(cache_dir=tmp_path)
    mtime = first.stat().st_mtime_ns
    second = materialize_workspace(cache_dir=tmp_path)
    assert second == first
    assert second.stat().st_mtime_ns == mtime


def test_materialize_dagster_config_writes_expected_content(tmp_path: Path) -> None:
    dagster_home = tmp_path / "dagster"

    path = materialize_dagster_config(dagster_home=dagster_home)

    assert path == dagster_home / "dagster.yaml"
    assert path.read_text(encoding="utf-8") == DAGSTER_CONFIG_CONTENT


def test_materialize_dagster_config_is_idempotent(tmp_path: Path) -> None:
    dagster_home = tmp_path / "dagster"

    first = materialize_dagster_config(dagster_home=dagster_home)
    mtime = first.stat().st_mtime_ns
    second = materialize_dagster_config(dagster_home=dagster_home)

    assert second == first
    assert second.stat().st_mtime_ns == mtime


def test_resolve_ephemeral_dagster_home_opts_out_of_telemetry(tmp_path: Path) -> None:
    from empiroar.testkit.cli.commands import _resolve_dagster_home

    dagster_root = tmp_path / "dagster"

    resolved = Path(
        _resolve_dagster_home(
            dagster_home=str(dagster_root), use_persisted_instance=False
        )
    )

    assert (dagster_root / "dagster.yaml").read_text(
        encoding="utf-8"
    ) == DAGSTER_CONFIG_CONTENT
    assert (resolved / "dagster.yaml").read_text(
        encoding="utf-8"
    ) == DAGSTER_CONFIG_CONTENT


def test_materialize_dagster_config_preserves_existing_file(tmp_path: Path) -> None:
    dagster_home = tmp_path / "dagster"
    dagster_home.mkdir()
    config = dagster_home / "dagster.yaml"
    existing_content = "telemetry:\n  enabled: true\n"
    config.write_text(existing_content, encoding="utf-8")

    materialize_dagster_config(dagster_home=dagster_home)

    assert config.read_text(encoding="utf-8") == existing_content


def test_cmd_dev_uses_materialized_workspace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from empiroar.testkit.cli.app import DevCommand
    from empiroar.testkit.cli import commands as commands_module
    from empiroar.testkit.settings import (
        PathsSettings,
        TestkitSettings,
        configure_settings,
        reset_settings,
    )

    reset_settings()
    configure_settings(
        settings=TestkitSettings(
            paths=PathsSettings(root=UPath(tmp_path / "testkit-root"))
        )
    )

    captured: dict[str, object] = {}

    def fake_run(
        command: list[str], *, cwd: Path, env: dict[str, str], check: bool
    ) -> object:
        del check
        captured["command"] = command
        captured["cwd"] = cwd
        captured["env"] = env

        class _Result:
            returncode = 0

        return _Result()

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(
        commands_module,
        "_resolve_dagster_home",
        lambda **kwargs: str(tmp_path / "dagster-home"),
    )

    with pytest.raises(SystemExit) as exc:
        DevCommand().cli_cmd()
    assert exc.value.code == 0

    workspace_flag_index = captured["command"].index("-w")  # type: ignore[union-attr]
    workspace_path = Path(captured["command"][workspace_flag_index + 1])  # type: ignore[index]
    assert workspace_path.is_file()
    assert workspace_path.read_text(encoding="utf-8") == WORKSPACE_CONTENT
    reset_settings()

"""Binding smoke and shipped-clap coverage for generated convert argv."""

from __future__ import annotations

import os
import pathlib
import subprocess

import pytest

from empiroar.core import ConvertConfig
from empiroar.testkit.core.cli_argv import argv


def test_convert_binding_returns_execution_tokens_without_shell_round_trip() -> None:
    config = ConvertConfig(
        "/output with spaces",
        description="owner's converted data",
        min_hwe=1e-6,
        threads=4,
    )

    tokens = config.to_cli_tokens()

    assert argv("/bin/empiroar", config) == ["/bin/empiroar", *tokens]
    assert tokens[:3] == ["--threads", "4", "convert"]
    assert tokens[tokens.index("--description") + 1] == "owner's converted data"


def test_convert_generated_tokens_are_accepted_by_shipped_clap() -> None:
    workspace = pathlib.Path(__file__).resolve().parents[3]
    default_target = (
        workspace.parents[1] / "target"
        if workspace.parent.name == ".worktrees"
        else workspace / "target"
    )
    configured_target = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", default_target))
    binary = configured_target / "debug" / "empiroar"
    if not binary.is_file():
        binary = configured_target / "release" / "empiroar"
    if not binary.is_file():
        pytest.skip(f"debug or release binary was not built: {binary}")

    config = ConvertConfig(
        "/output with spaces",
        description="owner's converted data",
        min_hwe=1e-6,
        optimize_layout=False,
        threads=2,
    )
    completed = subprocess.run(
        [str(binary), *config.to_cli_tokens(), "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Usage: empiroar convert" in completed.stdout

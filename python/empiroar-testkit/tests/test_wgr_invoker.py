"""WGR binding smoke and run-id recovery behavior."""

from __future__ import annotations

import pathlib

import pytest

from empiroar.core import WgrConfig
from empiroar.testkit.core.cli_argv import (
    CliInvocationNotConfiguredError,
    argv,
    wgr_run_id_added_since,
    wgr_run_ids_in_output,
)
from empiroar.testkit.core.invokers import (
    EmpiroarInvoker,
    WgrDefaultInvocationStrategy,
    code_version_from_settings,
)
from empiroar.testkit.core.primitives import OutputSpec, ToolExecution
from empiroar.testkit.settings import reset_settings

_WGR_TOOL_OUTPUT = OutputSpec(name="loco_offsets", output_type="loco_offsets")


def _write_sidecar(out_dir: pathlib.Path, run_id: str) -> None:
    metadata_dir = out_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    (metadata_dir / f"wgr_run__{run_id}.jsonl").write_text("{}\n")


def test_wgr_binding_delegates_to_generated_tokens() -> None:
    config = WgrConfig("/g", "/p", "/c", "/out", phenotypes=["y"], threads=4)
    assert argv("/bin/empiroar", config) == [
        "/bin/empiroar",
        *config.to_cli_tokens(),
    ]


def test_wgr_run_ids_in_output_tolerates_missing_metadata_dir(
    tmp_path: pathlib.Path,
) -> None:
    assert wgr_run_ids_in_output(str(tmp_path / "absent")) == frozenset()


def test_wgr_run_id_added_since_isolates_the_new_sidecar(
    tmp_path: pathlib.Path,
) -> None:
    _write_sidecar(tmp_path, "ffffffff-ffff-4fff-8fff-ffffffffffff")
    before = wgr_run_ids_in_output(str(tmp_path))
    _write_sidecar(tmp_path, "00000000-0000-4000-8000-000000000001")
    assert (
        wgr_run_id_added_since(str(tmp_path), before)
        == "00000000-0000-4000-8000-000000000001"
    )


def test_wgr_run_id_added_since_falls_back_when_no_new_sidecar(
    tmp_path: pathlib.Path,
) -> None:
    _write_sidecar(tmp_path, "00000000-0000-4000-8000-000000000001")
    before = wgr_run_ids_in_output(str(tmp_path))
    assert (
        wgr_run_id_added_since(str(tmp_path), before)
        == "00000000-0000-4000-8000-000000000001"
    )


def test_wgr_run_id_added_since_raises_when_output_has_no_metadata(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(RuntimeError, match="WGR output missing metadata directory"):
        wgr_run_id_added_since(str(tmp_path), frozenset())


def test_wgr_cli_mechanism_fails_fast_when_bin_unset() -> None:
    reset_settings()
    invoker = EmpiroarInvoker(
        code_version=code_version_from_settings(mechanism="cli"),
        mechanism="cli",
    )
    exe = ToolExecution(
        tool="wgr",
        inputs={},
        emits=(_WGR_TOOL_OUTPUT,),
        config={"wgr_config": WgrConfig("/g", "/p", "/c", "/out", phenotypes=["y"])},
    )
    with pytest.raises(CliInvocationNotConfiguredError, match="empiroar bin"):
        invoker.invoke(exe, "/tmp/out", WgrDefaultInvocationStrategy())

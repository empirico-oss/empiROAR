"""Real single-step Convert integration tests for the workflow public path.

These tests run the complete prototype against the installed Empiroar CLI:
the session's ``convert`` handle composes the tool-agnostic coordinator over
one real ``Popen`` convert child (a ``SubprocessInvoker`` installed as the
session default) resolved from a generated ``ConvertConfig``'s
``to_cli_tokens()`` alone, the JSON state repository persists the whole plan
with ``tool_name="convert"`` and raw ``{}`` provenance, and the
``RoarDataset`` reader / read-only ``ToolRun`` reconstructions observe the
native output. The config travels per call into ``run(config, ...)``.

The suite exercises no multi-step concurrency here (the generic scheduler
suite covers sequences); export modes stay out of this integration scope.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from empiroar.core import ConvertConfig
from empiroar.results import RoarDataset

from empiroar.dev.fixtures.plink_fixture import write_mini_plink
from empiroar.workflows.invokers.local.subprocess import SubprocessInvoker
from empiroar.workflows.model import InvocationStatus, ToolRunStatus
from empiroar.workflows.session import SessionContext
from empiroar.workflows.state import JsonRunStateBackend

pytestmark = pytest.mark.integration


def _require_binary(empiroar_binary: str | None) -> str:
    if empiroar_binary is None:
        pytest.skip("no 'empiroar' executable available on PATH")
    assert empiroar_binary is not None
    return empiroar_binary


def _thaw(value: Any) -> Any:
    """Recursively thaw a frozen plan value back to plain JSON shape.

    The owned plan freezes mappings into ``MappingProxyType`` and lists into
    tuples (``model.freeze_json``); the generated config constructor round
    trip expects the plain form, so reconstruction goes through this first.
    """
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(item) for item in value]
    return value


def _plink_to_roar_config(bed: Path, output: str, **overrides: object) -> ConvertConfig:
    """One deterministic PLINK-to-ROAR config over a written bed/bim/fam set."""
    settings: dict[str, object] = {
        "output": output,
        "bed": str(bed),
        "bim": str(bed.with_suffix(".bim")),
        "fam": str(bed.with_suffix(".fam")),
        "threads": 1,
        "write_mode": "overwrite",
        "optimize_layout": False,
    }
    settings.update(overrides)
    return ConvertConfig(**settings)


def _chromosomes(dataset: RoarDataset) -> set[str]:
    """The chromosome set the parsed metadata file mappings describe."""
    summary = dataset.summary
    assert summary is not None
    return {mapping.chrom for mapping in summary.file_mappings}


def _convert_executor_config_factory(tmp_path: Path) -> Callable[..., ConvertConfig]:
    """A config builder over one mini-PLINK fixture written under the test root."""

    bed_path, _, _ = write_mini_plink(tmp_path / "plink")

    def build(output: str, **overrides: object) -> ConvertConfig:
        return _plink_to_roar_config(bed=bed_path, output=output, **overrides)

    return build


def test_real_single_step_plink_to_roar_convert_through_the_session_handle(
    empiroar_binary: str | None,
    tmp_path: Path,
) -> None:
    """The sole ``convert-00000`` step succeeds with exactly the planned argv.

    The planned command is the resolved executable plus the assigned step
    config's generated tokens, with the ``convert`` subcommand appearing once.
    The plan assigns every config that declares no ``run_id`` a durable
    per-step log identity -- ``{workflow_run_id}-{sha256(step_key)[:16]}`` --
    before rendering, so the expected argv is rebuilt from the step's own
    assigned ``tool_config`` rather than the caller's original config. That
    one identity names the persisted ``tool_config``, the argv's ``--run-id``
    value, and the native ``convert_run__*.log`` under the roar output root.
    The output root contains ``metadata.json`` describing the two fixture
    chromosomes, and ``run.get_results()`` returns a ``RoarDataset`` at the
    configured output path with parsed metadata. The durable ``run.json``
    records ``tool_name == "convert"`` with raw ``{}`` provenance and the
    planned step config/command, and the per-step document records terminal
    process evidence. A separately reopened JSON ``ToolRun`` preserves the
    tool identity and reconstructs the same result root.
    """
    binary = _require_binary(empiroar_binary)
    build = _convert_executor_config_factory(tmp_path)
    config = build(str(tmp_path / "convert-output"), genotype_compression="snappy")
    state_dir = tmp_path / "convert-run-state"
    workspace_dir = tmp_path / "convert-workspace"
    ctx = SessionContext(state_backend=JsonRunStateBackend(str(state_dir)))
    ctx.set_default_invoker(
        SubprocessInvoker(
            empiroar_binary=binary,
            workspace_dir=str(workspace_dir),
        )
    )

    run = ctx.tools.convert.run(config, max_concurrency=1)
    assert run.status is ToolRunStatus.SUCCEEDED
    assert [step.status for step in run.steps] == [InvocationStatus.SUCCEEDED]
    assert run.tool_name == "convert"

    # The planned and executed command is the resolved executable plus the
    # assigned step config's generated tokens, with the convert subcommand
    # appearing once. The plan assigns the durable per-step log identity
    # before rendering, so the expected argv comes from the step's own
    # assigned tool_config -- not the original config, which declares no
    # run id of its own.
    step = run.steps[0]
    assigned = ConvertConfig(**_thaw(step.tool_config))
    planned = step.command
    assert planned.argv == (binary, *assigned.to_cli_tokens())
    assert planned.argv.count("convert") == 1

    # One meaningful log identity per step: derived from the workflow run id
    # and the step key, and named identically by the assigned config, the
    # step's durable tool_config and the rendered argv.
    assigned_run_id = (
        f"{run.run_id}-{hashlib.sha256(step.step_key.encode()).hexdigest()[:16]}"
    )
    assert len(run.run_id) == 32  # a generated uuid4-hex workflow identity
    assert len(assigned_run_id) == len(run.run_id) + 1 + 16
    assert assigned_run_id.startswith(f"{run.run_id}-")
    assert assigned.run_id == assigned_run_id
    assert step.tool_config["run_id"] == assigned_run_id
    assert planned.argv[planned.argv.index("--run-id") + 1] == assigned_run_id

    # The result reader observes the real ROAR dataset at the configured root.
    results = run.get_results()
    assert isinstance(results, RoarDataset)
    assert results.output_path == config.output
    assert results.summary is not None, "metadata.json must exist after a live convert"
    assert _chromosomes(results) == {"chr1", "chr2"}

    # Native metadata.json exists under the output root.
    assert Path(config.output).joinpath("metadata.json").is_file()

    # The native analysis log is named by the assigned per-step identity and
    # lives under the roar output root -- the dataset directory itself.
    assert (
        Path(config.output) / "logs" / f"convert_run__{assigned_run_id}.log"
    ).is_file()

    # Durable JSON state: tool_name, raw provenance, JSON-safe step config,
    # planned command, and per-step terminal process evidence.
    run_state_dir = state_dir / run.run_id
    assert not (run_state_dir / "logs").exists()
    run_document = json.loads((run_state_dir / "run.json").read_text())
    assert run_document["tool_name"] == "convert"
    assert run_document["provenance"] == {}
    planned_steps = run_document["steps"]
    assert len(planned_steps) == 1
    assert planned_steps[0]["step_key"] == "convert-00000"
    assert planned_steps[0]["tool_config"]["from"] == "plink"
    assert planned_steps[0]["tool_config"]["genotype_compression"] == "snappy"
    assert planned_steps[0]["tool_config"]["output"] == config.output
    assert planned_steps[0]["tool_config"]["run_id"] == assigned_run_id
    assert planned_steps[0]["command"]["argv"] == list(planned.argv)
    step_documents = list((run_state_dir / "steps").glob("*.json"))
    assert len(step_documents) == 1
    step_document = json.loads(step_documents[0].read_text())
    assert step_document["step_key"] == "convert-00000"
    assert step_document["status"] == "succeeded"
    assert step_document["exit_code"] == 0
    assert step_document["process_id"] is not None

    # The recorded step logs live under the independently configured
    # workspace root -- readable files that never appear inside JSON state.
    stdout_log = Path(step.stdout_location or "")
    stderr_log = Path(step.stderr_location or "")
    assert stdout_log.is_file() and stderr_log.is_file()
    assert run_state_dir not in stdout_log.parents
    assert run_state_dir not in stderr_log.parents
    assert workspace_dir in stdout_log.parents

    # A separately loaded durable run (session run discovery) preserves the
    # convert tool identity and reads the same result root through the
    # closed built-in dispatch.
    opened = SessionContext(state_backend=JsonRunStateBackend(str(state_dir))).get_run(
        run.run_id
    )
    assert opened.tool_name == "convert"
    assert opened.status is ToolRunStatus.SUCCEEDED
    reopened_results = opened.get_results()
    assert isinstance(reopened_results, RoarDataset)
    assert reopened_results.output_path == results.output_path
    assert _chromosomes(reopened_results) == _chromosomes(results)


def test_missing_plink_input_becomes_an_ordinary_failed_run(
    empiroar_binary: str | None,
    tmp_path: Path,
) -> None:
    """A native validation failure is a failed run, not an infrastructure error.

    One ordinary native failure (missing PLINK input) becomes a failed run
    rather than an infrastructure exception. The suite does not reuse
    ``get_results`` as failure evidence: ``RoarDataset.from_path`` is
    permissive and would happily wrap the non-root as a dataset.
    """
    binary = _require_binary(empiroar_binary)
    config = _plink_to_roar_config(
        bed=Path("/does/not/exist"),
        output=str(tmp_path / "missing-output"),
    )
    ctx = SessionContext(
        state_backend=JsonRunStateBackend(str(tmp_path / "failed-run-state"))
    )
    ctx.set_default_invoker(
        SubprocessInvoker(
            empiroar_binary=binary,
            workspace_dir=str(tmp_path / "failed-convert-workspace"),
        )
    )

    # run() returns a terminal failed run rather than raising: the
    # coordinator recorded the native nonzero exit as ordinary evidence.
    run = ctx.tools.convert.run(config, max_concurrency=1)
    assert run.status is ToolRunStatus.FAILED
    assert [step.status for step in run.steps] == [InvocationStatus.FAILED]
    step = run.steps[0]
    assert step.exit_code is not None and step.exit_code != 0

    # The reader is deliberately not consulted as failure evidence:
    # RoarDataset.from_path is permissive when metadata.json is absent.
    assert not (Path(config.output) / "metadata.json").exists()

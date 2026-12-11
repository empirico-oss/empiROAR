"""Real result-chaining integration test over the workflow public path.

These tests run the complete prototype against the installed Empiroar CLI:
one real PLINK-to-ROAR ``convert`` run feeds its typed ``RoarDataset``
reader straight into a downstream ``variant-filter`` config's annotated
``input`` parameter, proving the three chained surfaces end to end:

- identity: the reader a ``ToolRun.get_results()`` returns reports the
  producing run on ``__empiroar_input__()`` (tool, native run id for a
  single-step plan, workflow run id);
- persistence: the downstream config's ``input_provenance`` travels
  through the executor's plan into the durable JSON state (no schema
  change) and reads back identically from a freshly opened session --
  both from ``StepRun.tool_config`` and the ``StepRun.input_provenance``
  projection -- while never reaching the rendered argv;
- results: the chained run itself opens a typed reader with parsed
  metadata, carrying its own identity the same way.

The subprocess path is unaffected by provenance (the reader resolves to
its path string at config construction), so the same CLI binary the
convert integration suite resolves drives both runs.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from empiroar.core import ConvertConfig
from empiroar.results import RoarDataset

from empiroar.dev.fixtures.plink_fixture import write_mini_plink
from empiroar.workflows.invokers.local.subprocess import SubprocessInvoker
from empiroar.workflows.model import ToolRunStatus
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
    tuples (``model.freeze_json``); comparing a persisted record against the
    plain ``InputRef`` dict a reader reports needs the plain form first.
    """
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(item) for item in value]
    return value


def _plink_to_roar_config(bed: Path, output: str) -> ConvertConfig:
    """One deterministic PLINK-to-ROAR config over a written bed/bim/fam set."""
    return ConvertConfig(
        output=output,
        bed=str(bed),
        bim=str(bed.with_suffix(".bim")),
        fam=str(bed.with_suffix(".fam")),
        threads=1,
        write_mode="overwrite",
        optimize_layout=False,
    )


def test_chained_reader_carries_identity_and_lineage_persists(
    empiroar_binary: str | None,
    tmp_path: Path,
) -> None:
    """Chain one real convert run into one real variant-filter run.

    The upstream reader reports the producing convert run's full identity;
    the downstream config accepts it in place of its ``input`` path string
    and records the input reference as ``input_provenance``, which the
    executor persists in the step's durable ``tool_config`` (schema
    unchanged), renders nowhere in argv, and reads back identically from a
    newly opened session. The chained run's own reader reports its
    identity the same way.
    """
    binary = _require_binary(empiroar_binary)
    bed_path, _, _ = write_mini_plink(tmp_path / "plink")
    state_dir = tmp_path / "chain-run-state"
    workspace_dir = tmp_path / "chain-workspace"
    ctx = SessionContext(state_backend=JsonRunStateBackend(str(state_dir)))
    ctx.set_default_invoker(
        SubprocessInvoker(
            empiroar_binary=binary,
            workspace_dir=str(workspace_dir),
        )
    )

    # Upstream: one real convert run. Its typed reader reports the
    # producing run's identity: the assigned per-step native run id (the
    # plan holds exactly one step) and the workflow run id.
    convert_run = ctx.tools.convert.run(
        _plink_to_roar_config(bed_path, str(tmp_path / "raw")),
        max_concurrency=1,
    )
    assert convert_run.status is ToolRunStatus.SUCCEEDED
    raw = convert_run.get_results()
    assert isinstance(raw, RoarDataset)
    assert raw.summary is not None, "metadata.json must exist after a live convert"
    native_convert_id = convert_run.steps[0].tool_config["run_id"]
    assert isinstance(native_convert_id, str)
    reference = raw.__empiroar_input__()
    assert reference == {
        "kind": "RoarDataset",
        "path": convert_run.output_path,
        "tool": "convert",
        "run_id": native_convert_id,
        "workflow_run_id": convert_run.run_id,
    }

    # Chain: the reader stands in for the annotated ``input`` field; the
    # downstream config stores the resolved path and the run succeeds.
    filter_run = ctx.tools.variant_filter(
        input=raw,
        output=str(tmp_path / "filtered"),
        threads=1,
        write_mode="overwrite",
    ).run()
    assert filter_run.status is ToolRunStatus.SUCCEEDED
    step = filter_run.steps[0]
    assert step.tool_config["input"] == raw.output_path

    # Persistence: the input reference recorded at construction travels
    # through the executor's plan into the frozen step config, exactly as
    # the reader reported it.
    expected_lineage = {"input": _thaw(reference)}
    assert _thaw(step.tool_config["input_provenance"]) == expected_lineage

    # A newly opened session over the same state reads the same lineage
    # from the reopened step, both through the raw tool_config and the
    # StepRun.input_provenance projection.
    reopened = SessionContext(
        state_backend=JsonRunStateBackend(str(state_dir))
    ).get_run(filter_run.run_id)
    assert reopened.tool_name == "variant-filter"
    reopened_step = reopened.steps[0]
    assert _thaw(reopened_step.tool_config["input_provenance"]) == expected_lineage
    assert _thaw(reopened_step.input_provenance) == expected_lineage

    # The durable run document carries the same lineage under the
    # unchanged v3 schema.
    document = json.loads((state_dir / filter_run.run_id / "run.json").read_text())
    assert document["schema_version"] == 3
    persisted_input = document["steps"][0]["tool_config"]["input_provenance"]["input"]
    assert persisted_input["kind"] == "RoarDataset"
    assert persisted_input == _thaw(reference)

    # Argv: the rendered command addresses the resolved path and carries
    # no provenance token anywhere.
    argv = step.command.argv
    assert argv[argv.index("--input") + 1] == raw.output_path
    assert not any("provenance" in token for token in argv)

    # The chained run's own reader reports its identity the same way, so
    # a longer chain keeps every hop truthful.
    filtered = filter_run.get_results()
    assert isinstance(filtered, RoarDataset)
    assert filtered.summary is not None, "filtered output must be a live dataset"
    filtered_ref = filtered.__empiroar_input__()
    assert filtered_ref == {
        "kind": "RoarDataset",
        "path": filter_run.output_path,
        "tool": "variant-filter",
        "run_id": step.tool_config["run_id"],
        "workflow_run_id": filter_run.run_id,
    }

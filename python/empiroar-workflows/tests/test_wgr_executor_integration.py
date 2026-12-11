"""Real single-step WGR integration tests for the workflow public path.

These tests run the complete prototype against the installed Empiroar CLI:
the session's ``wgr`` handle composes the tool-agnostic coordinator with a
real ``SubprocessInvoker`` installed as the session default (one raw config
is the unchanged ``wgr-00000`` step), one real ``Popen`` WGR
child is resolved from a generated ``WgrConfig``'s ``to_cli_tokens()`` alone,
the JSON state repository persists the whole plan with ``tool_name="wgr"``,
and the ``WgrResults`` reader / read-only ``ToolRun`` reconstructions observe
the native output.

The suite exercises no multi-step concurrency here: raw WGR sequences are
covered by the generic scheduler suite, and error-if-exists
conflicts, cache sharing, and fold-assignment workflows stay out of this
integration scope.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from empiroar.core import WgrConfig
from empiroar.results import WgrResults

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


def _partition_tuples(results: WgrResults) -> set[tuple[str, str, str]]:
    return {
        (
            str(partition["sample_set_id"]),
            str(partition["phenotype_id"]),
            str(partition["chrom"]),
        )
        for partition in results.results.partitions()
    }


def test_real_single_step_wgr_through_the_session_handle(
    empiroar_binary: str | None,
    wgr_executor_config: Callable[..., WgrConfig],
    tmp_path: Path,
) -> None:
    """The sole ``wgr-00000`` step succeeds.

    ``run.get_results()`` returns a readable ``WgrResults`` with rows across
    the requested ``(sample_set_id, phenotype_id, chrom)`` partitions, and
    native WGR metadata sidecars (``metadata/wgr_run__*.jsonl``) are present
    under the output root. WGR currently writes no ``logs/`` sidecar next to
    the metadata; adding native log capture is out of scope, so only metadata
    is asserted. A separately reopened JSON ``ToolRun`` preserves
    ``tool_name="wgr"`` and constructs the same result root.
    """
    binary = _require_binary(empiroar_binary)
    config = wgr_executor_config()  # trait_q x chr1/chr2, one sample_set_id
    state_dir = tmp_path / "wgr-run-state"
    workspace_dir = tmp_path / "wgr-workspace"
    ctx = SessionContext(state_backend=JsonRunStateBackend(str(state_dir)))
    ctx.set_default_invoker(
        SubprocessInvoker(
            empiroar_binary=binary,
            workspace_dir=str(workspace_dir),
        )
    )

    run = ctx.tools.wgr.run(config, max_concurrency=1)
    assert run.status is ToolRunStatus.SUCCEEDED
    assert [step.status for step in run.steps] == [InvocationStatus.SUCCEEDED]
    assert run.tool_name == "wgr"

    # The result reader observes real WGR rows across the requested
    # partitions; argv came from the generated to_cli_tokens() projection.
    results = run.get_results()
    assert isinstance(results, WgrResults)
    assert _partition_tuples(results) == {
        ("all_samples", "trait_q", "chr1"),
        ("all_samples", "trait_q", "chr2"),
    }
    assert results.results.count_rows() > 0

    # Native metadata sidecars exist under the output root. WGR currently
    # publishes no logs/ sidecar, so the assertion stays metadata-only.
    output_root = Path(config.output)
    metadata_documents = list((output_root / "metadata").glob("wgr_run__*.jsonl"))
    assert len(metadata_documents) == 1

    # Durable JSON state exists directly under the configured root as
    # <state_dir>/<run_id>, and the sole step was recorded synchronously.
    run_state_dir = state_dir / run.run_id
    assert (run_state_dir / "run.json").is_file()
    assert len(list((run_state_dir / "steps").glob("*.json"))) == 1
    # The step workspace stays out of the state tree: logs live under the
    # independently configured workspace root.
    assert not (run_state_dir / "logs").exists()
    assert (workspace_dir / run.run_id).is_dir()

    # A separately loaded durable run (session run discovery) preserves the
    # wgr tool identity and reads the same result root through the closed
    # built-in dispatch.
    opened = SessionContext(state_backend=JsonRunStateBackend(str(state_dir))).get_run(
        run.run_id
    )
    assert opened.tool_name == "wgr"
    assert opened.status is ToolRunStatus.SUCCEEDED
    reopened_results = opened.get_results()
    assert isinstance(reopened_results, WgrResults)
    assert _partition_tuples(reopened_results) == _partition_tuples(results)
    assert reopened_results.results.count_rows() == results.results.count_rows()

"""Coordinator invariants.

An internally invalid plan is an ``InternalError``. WGR sequences have no
singleton restriction, native mode validation stays with the command, and
log observation imports no backend SDK.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
from empiroar.core import ConvertConfig, WgrConfig

import empiroar.workflows.executors as executors_module
from empiroar.workflows.exceptions import (
    InternalError,
    InvalidToolExecutionPlanError,
)
from empiroar.workflows.model import ToolRunStatus
from .support import (
    SINGLE_STEP_KEY,
    BackendProbe,
    FakeInvoker,
    convert_config,
    run_executor,
    session_for,
    step_scripts,
    thaw,
    wgr_config,
)

# ---------------------------------------------------------------------------
# coordinator invariants
# ---------------------------------------------------------------------------


def test_invalid_internal_plan_is_reported_as_an_internal_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan the coordinator itself assembled invalidly is an ``InternalError``.

    The internal coordinator builds every command and config snapshot
    itself from generated round trips, so a plan failing
    ``validate_execution_plan`` is a workflow bug, never a caller error:
    the translation seam wraps the plan error and fails before any backend
    initialization.
    """

    def rejecting_validator(plan: Any) -> None:
        raise InvalidToolExecutionPlanError("workflow produced a broken plan")

    monkeypatch.setattr(
        executors_module, "validate_execution_plan", rejecting_validator
    )
    probe = BackendProbe()
    invoker = FakeInvoker(step_scripts(**{SINGLE_STEP_KEY: True}))
    ctx = session_for(invoker, probe)

    with pytest.raises(InternalError, match="invalid tool execution plan") as raised:
        ctx.tools.convert.run(convert_config())

    assert isinstance(raised.value.__cause__, InvalidToolExecutionPlanError)
    assert probe.calls == 0
    assert invoker.submissions == []


def test_wgr_multi_config_sequences_have_no_singleton_restriction(
    tmp_path: Path,
) -> None:
    """A raw WGR sequence plans one step per config under WGR's index keys.

    Per-step WGR ownership is scientifically unresolved, so the generic
    contract does not reject a WGR fan-out. It assumes each complete config's
    own schema is safe for its steps: a homogeneous WGR sequence is plain
    multi-step input and the caller owns that scientific decision.
    """
    configs = [wgr_config(), wgr_config(target_chromosomes=["chr1"])]
    run, invoker = run_executor(
        tmp_path,
        configs,
        step_scripts(**{"wgr-00000": True, "wgr-00001": True}),
    )
    assert run.status is ToolRunStatus.SUCCEEDED
    assert run.tool_name == "wgr"
    assert [step.step_key for step in run.steps] == ["wgr-00000", "wgr-00001"]
    assert [command.step_key for command in invoker.submissions] == [
        "wgr-00000",
        "wgr-00001",
    ]
    for command, config, step in zip(
        invoker.submissions, configs, run.steps, strict=True
    ):
        owned = WgrConfig(**thaw(step.tool_config))
        assert command.argv == ("fake-empiroar", *owned.to_cli_tokens())
        assert (
            owned.to_dict()["target_chromosomes"]
            == config.to_dict()["target_chromosomes"]
        )


def test_native_mode_invalid_convert_config_still_plans_generated_argv(
    tmp_path: Path,
) -> None:
    """The coordinator does not duplicate native input/mode validation.

    A PLINK-input config with no bed/bim/fam paths is structurally valid at
    the Python boundary: planning and argv rendering succeed, and the native
    command owns refusing the combination as an ordinary failed step. (The
    fake invoker reports success here; only the planned argv is pinned.)
    """
    config = convert_config(bed=None, bim=None, fam=None)
    run, invoker = run_executor(
        tmp_path,
        config,
        step_scripts(**{SINGLE_STEP_KEY: True}),
    )
    assert run.status is ToolRunStatus.SUCCEEDED
    argv = invoker.submissions[0].argv
    owned = ConvertConfig(**thaw(run.steps[0].tool_config))
    assert argv == ("fake-empiroar", *owned.to_cli_tokens())
    assert "--bed" not in argv


# ---------------------------------------------------------------------------
# architecture guard: log observation does not import a backend SDK
# ---------------------------------------------------------------------------


def test_runs_and_log_capability_modules_import_no_gcp_sdk() -> None:
    """Log reading stays on the shared reader; no backend SDK in the views.

    ``runs.py`` resolves log locations through ``empiroar.results`` (the
    shared reader and the Rust naming rules) and the private workflows log
    capability -- a GCP Batch client or any GCP SDK module would mean
    the read model reached for backend machinery, which the capability
    injection deliberately keeps out.
    """
    module_path = Path(__file__).resolve().parents[2] / "empiroar" / "workflows"
    for module_name in ("runs.py", "logs/_logs.py"):
        tree = ast.parse((module_path / module_name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.split(".")[0].startswith(
                        ("google", "gc_batch")
                    ), (
                        f"workflows/{module_name} must not import "
                        f"{alias.name!r}: log observation uses the shared "
                        "reader, never a backend SDK"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.split(".")[0].startswith(
                    ("google", "gc_batch")
                ), f"workflows/{module_name} must not import {node.module!r}"

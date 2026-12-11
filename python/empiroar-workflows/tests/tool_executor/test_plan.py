"""Plan construction, canonical commands, and durable log identities.

Dry-run reports planned steps without side effects. Explicit run ids are
trimmed, collided, and probed before reservation; generated ids are not
probed. Commands render each step's own generated config.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from empiroar.core import ConvertConfig, WgrConfig
from empiroar.results import LogAvailability, RoarDataset, open_results
from empiroar.results.exceptions import LogRetrievalError
from empiroar.results.run_logs import _reader as logs_reader_module
from empiroar.results.run_logs._reader import RunLogReader
from obstore.store import MemoryStore

from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.model import InvocationContext, ToolRunStatus
from empiroar.workflows.session import SessionContext
from empiroar.workflows.state import InMemoryRunStateBackend, JsonRunStateBackend
from empiroar.workflows.tools.gwas.gwas import GwasBatching
from .support import (
    SINGLE_STEP_KEY,
    BackendProbe,
    FakeInvoker,
    ScriptedStep,
    _CHROMOSOMES,
    _derived_step_run_id,
    _persisted_step_config,
    convert_config,
    gwas_config,
    keyed_steps,
    patch_convert_reader,
    pca_config,
    run_executor,
    session_for,
    step_scripts,
    thaw,
)


def test_reader_less_tool_runs_steps_and_returns_none_results(
    tmp_path: Path,
) -> None:
    """A reader-less tool executes like any other and opens ``None`` results.

    ``PcaConfig``'s stub binding is ``R = None``: the run is fully typed
    and inspectable, and ``get_results`` yields ``None`` rather than
    pretending a reader exists.
    """
    probe = BackendProbe()
    invoker = FakeInvoker(step_scripts(**{"pca-00000": True}))
    ctx = session_for(invoker, probe)

    run = ctx.tools.pca.run(pca_config())
    assert run.status is ToolRunStatus.SUCCEEDED
    assert run.tool_name == "pca"
    assert run.steps[0].step_key == "pca-00000"
    assert run.get_results() is None

    preview = ctx.tools.pca.run(pca_config(), dry_run=True)
    assert preview.status is ToolRunStatus.QUEUED
    assert preview.get_results() is None


@pytest.mark.parametrize("destination", ["plink", "vcf"])
def test_export_convert_config_executes_but_rejects_reader_opening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    destination: str,
) -> None:
    """Documented Convert export forms execute but have no typed reader.

    The old Convert spec rejected every effective export destination during
    preflight because its only typed reader is ``RoarDataset``. The generic
    contract assumes each config's own schema is safe for its steps and runs
    the config as given. Reader opening fails with the workflow's explicit
    export contract instead of returning a seemingly valid ``RoarDataset``.
    """
    export = ConvertConfig(
        output="/data/out/export",
        input="/data/genetic.roar",
        to=destination,
    )
    probe = BackendProbe()
    invoker = FakeInvoker(step_scripts(**{SINGLE_STEP_KEY: True}))
    ctx = session_for(invoker, probe)
    recording = patch_convert_reader(monkeypatch)

    run = ctx.tools.convert.run(export)
    assert run.status is ToolRunStatus.SUCCEEDED
    assert run.output_path == export.output
    submitted = invoker.submissions[0]
    owned = ConvertConfig(**thaw(run.steps[0].tool_config))
    assert submitted.argv == ("fake-empiroar", *owned.to_cli_tokens())
    assert run.steps[0].tool_config["from"] == export.to_dict()["from"]
    with pytest.raises(ValueError, match="Convert export runs have no typed reader"):
        run.get_results()
    assert recording.calls == []


def test_reopened_historical_to_plink_run_still_rejects_reader_opening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recorded ``{"to": "roar", "to_plink": true}`` step stays an export.

    Runs persisted before ``--to-plink`` was removed keep ``to`` at its ROAR
    default and carry the export decision in the retired ``to_plink`` key. No
    constructor writes that key, so the record is injected as raw
    persisted plan state (published, then reopened by a fresh session) rather
    than executed. The historical reader fallback must keep classifying it as
    an export and the raw key must stay readable.
    """
    backend = JsonRunStateBackend(str(tmp_path / "state"))
    ctx = session_for(FakeInvoker(step_scripts()), backend)
    preview = ctx.tools.convert.run(
        convert_config(output="/data/out/historical", threads=1), dry_run=True
    )
    plan = preview._snapshot.plan
    historical = {
        **thaw(plan.steps[0].tool_config),
        "to": "roar",
        "to_plink": True,
    }
    backend.initialize(
        replace(plan, steps=(replace(plan.steps[0], tool_config=historical),))
    )
    recording = patch_convert_reader(monkeypatch)

    reopened = SessionContext(
        state_backend=JsonRunStateBackend(backend.state_dir)
    ).get_run(preview.run_id)

    assert reopened.steps[0].tool_config["to"] == "roar"
    assert reopened.steps[0].tool_config["to_plink"] is True
    with pytest.raises(ValueError, match="Convert export runs have no typed reader"):
        reopened.get_results()
    assert recording.calls == []


# ---------------------------------------------------------------------------
# plan construction and canonical command content
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("entry_point", ["run", "submit"])
def test_dry_run_reports_the_planned_steps_without_execution_side_effects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry_point: str,
) -> None:
    keys = ("k0", "k1")
    steps = keyed_steps(
        *keys,
        patches={
            "k0": {"chromosomes": [_CHROMOSOMES[0]]},
            "k1": {"chromosomes": [_CHROMOSOMES[1]]},
        },
    )
    invoker = FakeInvoker({})
    probe = BackendProbe()
    ctx = session_for(invoker, probe)

    def reject_thread(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("dry-run planning must not create a coordinator thread")

    monkeypatch.setattr(threading, "Thread", reject_thread)
    run = getattr(ctx.tools.convert, entry_point)(
        steps,
        max_concurrency=2,
        dry_run=True,
    )

    assert run.status is ToolRunStatus.QUEUED
    assert [step.step_key for step in run.steps] == list(keys)
    for step in run.steps:
        derived = ConvertConfig(**thaw(step.tool_config))
        assert step.command.argv == ("fake-empiroar", *derived.to_cli_tokens())
    assert invoker.submissions == []
    assert probe.calls == 0
    assert not (tmp_path / "state").exists()


@pytest.mark.parametrize("entry_point", ["run", "submit"])
@pytest.mark.parametrize("dry_run", ["false", 1, None])
def test_dry_run_rejects_non_boolean_values_before_side_effects(
    tmp_path: Path,
    entry_point: str,
    dry_run: Any,
) -> None:
    probe = BackendProbe()
    invoker = FakeInvoker({})
    ctx = session_for(invoker, probe)

    with pytest.raises(InvalidConfigurationError, match="dry_run"):
        getattr(ctx.tools.convert, entry_point)(
            convert_config(),
            dry_run=dry_run,
        )

    assert invoker.submissions == []
    assert probe.calls == 0
    assert not (tmp_path / "state").exists()


def test_dry_run_registers_no_state_and_creates_no_workspace(tmp_path: Path) -> None:
    """A dry run bypasses the configured backend, registration, and storage.

    The preview run is observable only through the returned ToolRun: the
    coordinator never consults the backend, the backend publishes no reader
    entry, no workspace is created, and nothing is submitted.
    """
    backend = InMemoryRunStateBackend()
    invoker = FakeInvoker(step_scripts(**{SINGLE_STEP_KEY: True}))
    ctx = session_for(invoker, backend)

    preview = ctx.tools.convert.run(convert_config(), dry_run=True)

    assert preview.status is ToolRunStatus.QUEUED
    assert invoker.submissions == []
    with pytest.raises(FileNotFoundError):
        backend.get_reader(preview.run_id)
    assert not (tmp_path / "state").exists()


@pytest.mark.parametrize("dry_run", [False, True])
def test_reader_provenance_survives_plan_persistence_and_reopen(
    tmp_path: Path, dry_run: bool
) -> None:
    """Pin nested lineage at every config rebuild without executing a binary.

    Args:
        tmp_path: Isolated inputs, output and JSON state location.
        dry_run: Whether to persist the preview plan explicitly; dry runs
            intentionally never publish to the configured backend themselves.
    """
    raw = RoarDataset.from_path(str(tmp_path / "raw"))
    loco_path = tmp_path / "loco"
    loco_path.mkdir()
    loco = open_results(
        WgrConfig.tool(),
        str(loco_path),
        run_id="upstream-native",
        workflow_run_id="upstream-workflow",
    )
    config = gwas_config(genetic_data=raw, loco_root=loco, output=str(tmp_path / "out"))
    expected = config.input_provenance
    backend = JsonRunStateBackend(str(tmp_path / "state"))
    invoker = FakeInvoker(step_scripts(**{"gwas-00000": True}))
    ctx = session_for(invoker, backend)
    run = ctx.tools.gwas.run(config, dry_run=dry_run)
    assert thaw(run.steps[0].input_provenance) == expected
    if dry_run:
        assert invoker.submissions == []
        with pytest.raises(FileNotFoundError):
            backend.get_reader(run.run_id)
        # Preview persistence is opt-in here, not a change to dry-run semantics.
        backend.initialize(run._snapshot.plan)
    else:
        assert len(invoker.submissions) == 1

    persisted = backend.get_reader(run.run_id).snapshot()
    assert thaw(persisted.plan.steps[0].tool_config["input_provenance"]) == expected
    reopened = SessionContext(
        state_backend=JsonRunStateBackend(backend.state_dir)
    ).get_run(run.run_id)
    assert thaw(reopened.steps[0].tool_config["input_provenance"]) == expected
    assert thaw(reopened.steps[0].input_provenance) == expected
    # Resolving logs reconstructs the native config from recursively frozen
    # tool_config. A shallow thaw would reject the nested provenance records.
    status = reopened.steps[0].get_log_status()
    assert status.availability is not LogAvailability.IDENTITY_UNAVAILABLE, (
        status.detail
    )


def test_plan_records_generated_commands_and_owned_surfaces(tmp_path: Path) -> None:
    config = convert_config()
    run, invoker = run_executor(
        tmp_path,
        config,
        step_scripts(**{SINGLE_STEP_KEY: True}),
        binary="fake-empiroar",
    )
    owned = ConvertConfig(**thaw(run.steps[0].tool_config))
    expected_argv = ("fake-empiroar", *owned.to_cli_tokens())
    assert run.status is ToolRunStatus.SUCCEEDED
    assert [command.step_key for command in invoker.submissions] == [SINGLE_STEP_KEY]
    submitted = invoker.submissions[0]
    assert submitted.argv == expected_argv
    assert dict(submitted.env) == {}

    assert run.tool_name == "convert"
    assert run.output_path == config.output
    assert thaw(run.steps[0].tool_config) == _persisted_step_config(
        config, run.run_id, SINGLE_STEP_KEY
    )
    assert dict(run.provenance) == {}
    assert run.invoker_type == "FakeInvoker"
    assert dict(run.invoker_config) == {"empiroar_binary": "fake-empiroar"}
    assert len(run.run_id) == 32  # uuid4 hex, non-empty
    assert run.steps[0].step_key == SINGLE_STEP_KEY
    assert run.steps[0].command.argv == expected_argv


def test_command_building_uses_the_executable_property_not_invoker_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """argv comes from the protocol property even when to_config omits it.

    ``to_config()`` is persistence only: a backend that keeps the executable
    out of its persisted config still builds correct commands as long as the
    read-only ``executable`` property exists.
    """
    config = convert_config()
    invoker = FakeInvoker(
        step_scripts(**{SINGLE_STEP_KEY: True}), empiroar_binary="property-binary"
    )
    monkeypatch.setattr(invoker, "to_config", lambda: {})
    probe = BackendProbe()
    ctx = session_for(invoker, probe)
    run = ctx.tools.convert.run(
        config,
    )
    assert run.status is ToolRunStatus.SUCCEEDED
    owned = ConvertConfig(**thaw(run.steps[0].tool_config))
    expected_argv = ("property-binary", *owned.to_cli_tokens())
    assert invoker.submissions[0].argv == expected_argv
    # the persisted config carries no executable and no behavior followed it
    assert dict(run.invoker_config) == {}


def test_multi_step_commands_reflect_each_steps_own_config(tmp_path: Path) -> None:
    """Every step's argv is its own derived config's tokens, never a mirror.

    This ports the batched-argv coverage: one shared output root, one step
    per key, each step's command rendered from that step's own config
    through the generated ``to_cli_tokens()``.
    """
    keys = ("k0", "k1", "k2")
    steps = keyed_steps(
        *keys,
        patches={
            "k0": {"chromosomes": [_CHROMOSOMES[0]]},
            "k1": {"chromosomes": [_CHROMOSOMES[1]]},
            "k2": {"chromosomes": [_CHROMOSOMES[2]]},
        },
    )
    base = convert_config()
    run, invoker = run_executor(
        tmp_path,
        steps,
        step_scripts(**{key: True for key in keys}),
        max_concurrency=2,
    )
    assert run.status is ToolRunStatus.SUCCEEDED
    assert dict(run.provenance) == {}
    submitted = {command.step_key: command.argv for command in invoker.submissions}
    assert set(submitted) == set(keys)
    for step in run.steps:
        derived = ConvertConfig(**thaw(step.tool_config))
        assert derived.to_dict() != base.to_dict()  # per-step patches applied
        # every step's argv is the resolved binary plus that step's own
        # generated tokens; nothing is mirrored or hand-formatted
        assert submitted[step.step_key] == (
            "fake-empiroar",
            *derived.to_cli_tokens(),
        )
        assert submitted[step.step_key] != (
            "fake-empiroar",
            *base.to_cli_tokens(),
        )


def test_multi_step_plans_carry_no_tool_specific_hidden_validations(
    tmp_path: Path,
) -> None:
    """A config field that is not gated by the coordinator is plain data to it.

    Shared unpartitioned secondary outputs are accepted on multi-step plans,
    so the GWAS facade does not gate them. The coordinator plans and runs whatever complete
    configs it is handed with no per-tool special cases, so a multi-step
    plan whose every step writes the same secondary output executes.
    """
    keys = ("k0", "k1")
    base = convert_config(resource_profile_output_timeseries="/data/secondary/output")
    steps = keyed_steps(
        *keys,
        base=base,
        patches={
            "k0": {"chromosomes": [_CHROMOSOMES[0]]},
            "k1": {"chromosomes": [_CHROMOSOMES[1]]},
        },
    )
    run, _ = run_executor(
        tmp_path,
        steps,
        step_scripts(**{key: True for key in keys}),
        max_concurrency=2,
    )
    assert run.status is ToolRunStatus.SUCCEEDED
    for step in run.steps:
        assert step.tool_config["resource_profile_output_timeseries"] == (
            "/data/secondary/output"
        )


def test_safe_custom_step_keys_receive_identity_only_workspace_contexts(
    tmp_path: Path,
) -> None:
    """A facade-emitted custom key gets exactly the run identity for submission.

    Encoded workspace derivation moved to ``SubprocessInvoker`` in this
    change: the coordinator hands every backend
    ``InvocationContext(run_id=...)`` and nothing else, which remote
    backends correlate and the local backend pairs with its configured
    workspace root. Step-key bounds and path safety are validated where
    keys are constructed -- the ``Steps`` value -- so only validated keys
    can reach the coordinator at all.
    """
    step_key = "k-with-space"
    run, invoker = run_executor(
        tmp_path,
        keyed_steps(step_key),
        {step_key: ScriptedStep()},
    )

    assert run.status is ToolRunStatus.SUCCEEDED
    [context] = invoker.invocation_contexts
    assert context == InvocationContext(run_id=run.run_id)


# ---------------------------------------------------------------------------
# durable log identities: per-step assignment and pre-reservation validation
# ---------------------------------------------------------------------------


def test_steps_without_a_run_id_get_one_durable_identity_in_config_and_argv(
    tmp_path: Path,
) -> None:
    """A plan assigns one per-step log id before rendering either surface.

    The workflow run id is generated before any step renders,
    and each config without a caller ``run_id`` is rebuilt with
    ``{workflow_run_id}-{sha256(step_key).hexdigest()[:16]}``, so the
    persisted ``tool_config`` and the submitted argv name the same 49-byte
    id -- never a hand-assembled argv or a second render of the raw config.
    """
    config = convert_config(output=str(tmp_path / "out"))
    run, invoker = run_executor(
        tmp_path,
        config,
        step_scripts(**{SINGLE_STEP_KEY: True}),
    )
    expected = _derived_step_run_id(run.run_id, SINGLE_STEP_KEY)
    step = run.steps[0]
    assert step.tool_config["run_id"] == expected
    assert len(expected) == len(run.run_id) + 1 + 16
    tokens = invoker.submissions[0].argv
    assert tokens[tokens.index("--run-id") + 1] == expected
    # the workflow identity recorded for the run is the generated prefix
    assert expected.startswith(f"{run.run_id}-")


def test_explicit_run_id_is_trimmed_and_preserved_everywhere(tmp_path: Path) -> None:
    """A caller-supplied id is canonicalized (trimmed) before persistence.

    The persisted config and the rendered argv carry the same trimmed value,
    so native dispatch and the durable plan agree on one identity.
    """
    config = convert_config(output=str(tmp_path / "out"), run_id="  wf-1  ")
    run, invoker = run_executor(
        tmp_path,
        config,
        step_scripts(**{SINGLE_STEP_KEY: True}),
    )
    step = run.steps[0]
    assert step.tool_config["run_id"] == "wf-1"
    tokens = invoker.submissions[0].argv
    assert tokens[tokens.index("--run-id") + 1] == "wf-1"


def _expect_no_reservation_and_no_submission(
    invoke: Callable[[], Any], probe: BackendProbe, invoker: FakeInvoker
) -> InvalidConfigurationError:
    """One rejected identity fails before reservation, submission, or threads.

    Args:
        invoke: The handle call that must raise the error.
        probe: The state backend proving nothing was reserved (``calls == 0``).
        invoker: The fake backend proving nothing was submitted.

    Returns:
        The raised error, for message-level assertions.
    """
    with pytest.raises(InvalidConfigurationError) as caught:
        invoke()
    assert probe.calls == 0
    assert invoker.submissions == []
    return caught.value


def test_duplicate_explicit_run_ids_are_rejected_before_any_state_or_submission(
    tmp_path: Path,
) -> None:
    """Plan-wide canonical identities must be unique."""
    config = convert_config(output=str(tmp_path / "out"), run_id=" wf-1 ")
    probe = BackendProbe()
    invoker = FakeInvoker({})
    ctx = session_for(invoker, probe)
    error = _expect_no_reservation_and_no_submission(
        lambda: ctx.tools.convert.run([config, config]), probe, invoker
    )
    message = str(error)
    assert "convert-00000" in message
    assert "convert-00001" in message
    assert "run_id" in message


def test_gwas_batching_inherited_run_ids_collide_before_state_or_submission(
    tmp_path: Path,
) -> None:
    """A batched config's inherited explicit id collides across its steps."""
    config = gwas_config(
        output=str(tmp_path / "gwas-out"),
        target_chromosomes=["chr1", "chr2"],
        run_id="batched-id",
    )
    probe = BackendProbe()
    invoker = FakeInvoker({})
    ctx = session_for(invoker, probe)
    steps = GwasBatching(chroms_per_batch=1).split(config)
    error = _expect_no_reservation_and_no_submission(
        lambda: ctx.tools.gwas.run(steps), probe, invoker
    )
    message = str(error)
    assert "batched-id" in message
    assert "run_id" in message


def test_existing_local_final_log_blocks_an_explicit_id_before_reservation(
    tmp_path: Path,
) -> None:
    """An explicit id whose final log already exists is rejected early."""
    out = tmp_path / "local-out"
    log_root = out / "logs"
    log_root.mkdir(parents=True)
    (log_root / "convert_run__wf-1.log").write_text("stale\n", encoding="utf-8")
    config = convert_config(output=str(out), run_id="wf-1")
    probe = BackendProbe()
    invoker = FakeInvoker({})
    ctx = session_for(invoker, probe)
    with pytest.raises(InvalidConfigurationError) as caught:
        ctx.tools.convert.run(config)
    assert "convert_run__wf-1.log" in str(caught.value)
    assert probe.calls == 0
    assert invoker.submissions == []


def test_existing_cloud_parts_block_an_explicit_id_before_reservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing parts over object stores collide without any network."""
    store = MemoryStore()
    store.put("root/logs/gwas_run__wf-1.log.d/part-000001.log", b"stale bytes")
    monkeypatch.setattr(logs_reader_module, "_logs_store", lambda location: store)
    config = gwas_config(output="gs://b/root", run_id="wf-1")
    probe = BackendProbe()
    invoker = FakeInvoker({})
    ctx = session_for(invoker, probe)
    with pytest.raises(InvalidConfigurationError) as caught:
        ctx.tools.gwas.run(config)
    assert "gs://b/root/logs/gwas_run__wf-1.log" in str(caught.value)
    assert probe.calls == 0
    assert invoker.submissions == []


def test_probe_failures_block_explicit_id_submission_with_the_cause_chained(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unverifiable explicit identity fails closed before reservation."""
    retrieval = LogRetrievalError(
        "gs://b/root/logs/gwas_run__wf-1.log", RuntimeError("403 policy denied")
    )

    def denied_probe(location: Any) -> bool:
        raise retrieval

    monkeypatch.setattr(RunLogReader, "probe_exists", denied_probe)
    config = gwas_config(output="gs://b/root", run_id="wf-1")
    probe = BackendProbe()
    invoker = FakeInvoker({})
    ctx = session_for(invoker, probe)
    with pytest.raises(InvalidConfigurationError) as caught:
        ctx.tools.gwas.run(config)
    assert caught.value.__cause__ is retrieval
    assert probe.calls == 0
    assert invoker.submissions == []


def test_generated_log_ids_never_trigger_a_storage_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The existence check is explicit-identity-only."""
    probes: list[Any] = []

    def counting_probe(location: Any) -> bool:
        probes.append(location)
        raise AssertionError("generated identities must not probe storage")

    monkeypatch.setattr(RunLogReader, "probe_exists", counting_probe)
    config = convert_config(output=str(tmp_path / "out"))
    run, _ = run_executor(
        tmp_path,
        config,
        step_scripts(**{SINGLE_STEP_KEY: True}),
    )
    assert run.status is ToolRunStatus.SUCCEEDED
    assert probes == []


def test_convert_config_round_trip_keeps_the_reserved_from_field(
    tmp_path: Path,
) -> None:
    """The config rebuild and the validation decode both survive ``from``."""
    config = convert_config(output=str(tmp_path / "out"), run_id="wf-1")
    run, _ = run_executor(
        tmp_path,
        config,
        step_scripts(**{SINGLE_STEP_KEY: True}),
    )
    step = run.steps[0]
    assert step.tool_config["from"] == "plink"
    assert step.tool_config["run_id"] == "wf-1"

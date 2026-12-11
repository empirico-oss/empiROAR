"""Preflight validation and the generic input contract.

Concurrency, poll interval, executable, mixed-config rejection, empty steps,
differing output paths, and non-config inputs fail before any state or
submission. Valid inputs keep their keys, provenance, and facade split.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from empiroar.core import ConvertConfig, GwasConfig

import empiroar.workflows.executors as executors_module
from empiroar.workflows.batching import Steps
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.executors import _MAX_CONCURRENCY_CEILING
from empiroar.workflows.model import InvocationStatus, ToolRunStatus
from empiroar.workflows.session import SessionContext
from empiroar.workflows.tools.gwas.gwas import GwasBatching
from .support import (
    SINGLE_STEP_KEY,
    SUCCEEDED,
    BackendProbe,
    FakeInvoker,
    ScriptedStep,
    _CHROMOSOMES,
    _persisted_step_config,
    convert_config,
    gwas_config,
    handle_for,
    keyed_steps,
    run_executor,
    session_for,
    step_scripts,
    thaw,
)

# ---------------------------------------------------------------------------
# preflight validation: concurrency, invoker and backend surfaces
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [0, -1, 1.5, True, "2", None, _MAX_CONCURRENCY_CEILING + 1],
    ids=["zero", "negative", "float", "bool", "string", "none", "ceiling"],
)
def test_invalid_max_concurrency_fails_before_factory_or_submission(
    tmp_path: Path, value: Any
) -> None:
    probe = BackendProbe()
    invoker = FakeInvoker(step_scripts())
    ctx = session_for(invoker, probe)
    with pytest.raises(InvalidConfigurationError, match="max_concurrency"):
        ctx.tools.convert.run(
            convert_config(),
            max_concurrency=value,
        )
    assert probe.calls == 0
    assert invoker.submissions == []
    assert not (tmp_path / "state").exists()


@pytest.mark.parametrize(
    "value",
    [0, -1, True, "10", None, float("nan"), float("inf")],
    ids=["zero", "negative", "bool", "string", "none", "nan", "infinity"],
)
def test_invalid_poll_interval_fails_before_factory_or_submission(
    tmp_path: Path, value: Any
) -> None:
    """A bad poll interval is rejected in preflight before any side effect."""
    probe = BackendProbe()
    invoker = FakeInvoker(step_scripts())
    ctx = session_for(invoker, probe)
    with pytest.raises(InvalidConfigurationError, match="poll_interval_seconds"):
        ctx.tools.convert.run(convert_config(), poll_interval_seconds=value)
    assert probe.calls == 0
    assert invoker.submissions == []
    assert not (tmp_path / "state").exists()


@pytest.mark.parametrize(
    ("interval", "expected"),
    [(10.0, [10.0]), (10, [10.0])],
    ids=["float", "int"],
)
def test_poll_interval_seconds_paces_the_between_pass_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interval: float,
    expected: list[float],
) -> None:
    """The per-call interval, not the module default, paces between-pass waits.

    One step stays RUNNING for the first pass and succeeds on the second,
    so the loop performs exactly one wakeable between-pass wait; the wake
    slice is raised past the interval so that one wait is one full-length
    ``_sleep`` call, making the observed duration the configured interval.
    """
    sleeps: list[float] = []
    monkeypatch.setattr(
        executors_module, "_sleep", lambda seconds: sleeps.append(seconds)
    )
    monkeypatch.setattr(executors_module, "_WAKE_SLICE_SECONDS", 1e9)
    invoker = FakeInvoker(
        step_scripts(
            k0=ScriptedStep(
                poll_sequence=(InvocationStatus.RUNNING, InvocationStatus.SUCCEEDED)
            )
        )
    )
    ctx = session_for(invoker, BackendProbe())
    run = handle_for(keyed_steps("k0"), ctx).run(
        keyed_steps("k0"),
        poll_interval_seconds=interval,
    )
    assert run.status is ToolRunStatus.SUCCEEDED
    assert sleeps == expected


def test_default_poll_interval_paces_the_between_pass_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the keyword the coordinator keeps the module default pacing."""
    sleeps: list[float] = []
    monkeypatch.setattr(
        executors_module, "_sleep", lambda seconds: sleeps.append(seconds)
    )
    monkeypatch.setattr(executors_module, "_WAKE_SLICE_SECONDS", 1e9)
    invoker = FakeInvoker(
        step_scripts(
            k0=ScriptedStep(
                poll_sequence=(InvocationStatus.RUNNING, InvocationStatus.SUCCEEDED)
            )
        )
    )
    ctx = session_for(invoker, BackendProbe())
    steps = keyed_steps("k0")
    run = handle_for(steps, ctx).run(steps)
    assert run.status is ToolRunStatus.SUCCEEDED
    assert sleeps == [executors_module._POLL_INTERVAL_SECONDS]


def test_spec_run_accepts_poll_interval_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The spec execution path forwards the interval to the coordinator.

    ``ctx.tools.<tool>(...)`` returns a spec whose ``run`` dispatches
    through the shared session bridge, so the per-call pacing keyword must
    arrive verbatim -- the exact surface the feature request names.
    """
    sleeps: list[float] = []
    monkeypatch.setattr(
        executors_module, "_sleep", lambda seconds: sleeps.append(seconds)
    )
    monkeypatch.setattr(executors_module, "_WAKE_SLICE_SECONDS", 1e9)
    invoker = FakeInvoker(
        step_scripts(
            **{
                SINGLE_STEP_KEY: ScriptedStep(
                    poll_sequence=(InvocationStatus.RUNNING, InvocationStatus.SUCCEEDED)
                )
            }
        )
    )
    ctx = session_for(invoker, BackendProbe())
    spec = ctx.tools.convert(**thaw(convert_config().to_dict()))
    run = spec.run(poll_interval_seconds=10.0)
    assert run.status is ToolRunStatus.SUCCEEDED
    assert sleeps == [10.0]


@pytest.mark.parametrize("bad_executable", ["", None, 7], ids=["empty", "none", "int"])
def test_invalid_executable_property_fails_before_plan_or_state_creation(
    tmp_path: Path, bad_executable: Any
) -> None:
    """A bad invoker ``executable`` surface fails before any run exists.

    The session holds no invoker itself, so the structural surface check
    runs where the per-call coordinator is composed -- inside the
    execution call, still before any plan, state, or submission.
    """

    class BadExecutableInvoker(FakeInvoker):
        @property
        def executable(self) -> Any:
            return bad_executable

    probe = BackendProbe()
    ctx = session_for(BadExecutableInvoker(step_scripts()), probe)
    with pytest.raises(TypeError, match="executable"):
        ctx.tools.convert.run(convert_config())
    assert probe.calls == 0
    assert not (tmp_path / "state").exists()


def test_missing_executable_property_fails_before_plan_or_state_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the attribute is deleted straight off the fake, so getattr with a
    # default reports it missing exactly as a property-less backend would
    monkeypatch.delattr(FakeInvoker, "executable")
    probe = BackendProbe()
    ctx = session_for(FakeInvoker(step_scripts()), probe)
    with pytest.raises(TypeError, match="executable"):
        ctx.tools.convert.run(convert_config())
    assert probe.calls == 0
    assert not (tmp_path / "state").exists()


def test_session_rejects_an_invalid_state_backend_at_construction() -> None:
    """A structural backend collaborator fails where the session is composed."""
    with pytest.raises(TypeError, match="state_backend"):
        SessionContext(state_backend=object())  # type: ignore[arg-type]


def test_max_concurrency_defaults_to_one_and_never_exceeds_the_limit(
    tmp_path: Path,
) -> None:
    keys = [f"k{i}" for i in range(4)]
    scripts = {
        key: ScriptedStep(
            poll_sequence=(InvocationStatus.RUNNING, InvocationStatus.SUCCEEDED),
            result=SUCCEEDED,
        )
        for key in keys
    }
    steps = keyed_steps(*keys)

    _, slow_invoker = run_executor(tmp_path, steps, scripts, max_concurrency=1)
    assert slow_invoker.max_active == 1

    _, wide_invoker = run_executor(tmp_path / "wide", steps, scripts, max_concurrency=2)
    assert wide_invoker.max_active == 2


# ---------------------------------------------------------------------------
# generic input contract: bare config, sequences, Steps, mixed/empty rejection
# ---------------------------------------------------------------------------


def test_bare_config_normalizes_to_one_index_keyed_step(tmp_path: Path) -> None:
    """A single config is one run of one step under the raw index key."""
    config = convert_config()
    run, invoker = run_executor(
        tmp_path,
        config,
        step_scripts(**{SINGLE_STEP_KEY: True}),
    )
    assert run.status is ToolRunStatus.SUCCEEDED
    assert run.tool_name == "convert"
    assert [step.step_key for step in run.steps] == [SINGLE_STEP_KEY]
    assert [command.step_key for command in invoker.submissions] == [SINGLE_STEP_KEY]
    assert thaw(run.steps[0].tool_config) == _persisted_step_config(
        config, run.run_id, SINGLE_STEP_KEY
    )


def test_bare_config_of_any_generated_tool_uses_its_own_index_keys(
    tmp_path: Path,
) -> None:
    """The index key prefix is the config's own tool name, not a fixed one."""
    probe = BackendProbe()
    invoker = FakeInvoker(step_scripts(**{"gwas-00000": True}))
    ctx = session_for(invoker, probe)
    run = ctx.tools.gwas.run(gwas_config())
    assert run.tool_name == "gwas"
    assert run.steps[0].step_key == "gwas-00000"
    assert invoker.submissions[0].step_key == "gwas-00000"


@pytest.mark.parametrize("entry_point", ["run", "submit"])
def test_sequence_input_assigns_positional_index_keys(
    tmp_path: Path, entry_point: str
) -> None:
    """Each config in a sequence becomes its own positionally keyed step.

    Equal config values are legal raw input: keys encode position, never
    config content.
    """
    config = convert_config()
    scripts = step_scripts(
        **{
            "convert-00000": True,
            "convert-00001": True,
            "convert-00002": True,
        }
    )
    invoker = FakeInvoker(scripts)
    probe = BackendProbe()
    ctx = session_for(invoker, probe)
    run = getattr(ctx.tools.convert, entry_point)(
        [config, config, config],
        poll_interval_seconds=0.05,
    )
    if entry_point == "submit":
        run.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert run.status is ToolRunStatus.SUCCEEDED
    assert [step.step_key for step in run.steps] == [
        "convert-00000",
        "convert-00001",
        "convert-00002",
    ]
    assert [command.step_key for command in invoker.submissions] == [
        "convert-00000",
        "convert-00001",
        "convert-00002",
    ]


@pytest.mark.parametrize(
    "first_convert", [True, False], ids=["convert-first", "gwas-first"]
)
def test_mixed_config_lists_are_rejected_at_runtime_in_both_orders(
    tmp_path: Path, first_convert: bool
) -> None:
    """A list mixing config types is rejected before any side effect.

    Pyright infers a union reader for such a list; the handle boundary
    rejects it synchronously -- the foreign entry is named with its own
    position and type -- before state creation or invoker submission.
    """
    probe = BackendProbe()
    invoker = FakeInvoker(step_scripts())
    ctx = session_for(invoker, probe)
    convert = convert_config()
    gwas = gwas_config()
    mixed = [convert, gwas] if first_convert else [gwas, convert]

    with pytest.raises(ValueError, match="'GwasConfig' value"):
        ctx.tools.convert.run(mixed)  # type: ignore[arg-type]

    assert probe.calls == 0
    assert invoker.submissions == []
    assert not (tmp_path / "state").exists()


def test_mixed_steps_collections_and_configs_are_rejected(tmp_path: Path) -> None:
    """A homogeneous list of Steps values is not a list of configs either."""
    probe = BackendProbe()
    invoker = FakeInvoker(step_scripts())
    ctx = session_for(invoker, probe)
    with pytest.raises(ValueError, match="'Steps' value"):
        ctx.tools.convert.run(  # type: ignore[arg-type]
            [keyed_steps("k0"), keyed_steps("k1")]
        )
    assert probe.calls == 0
    assert invoker.submissions == []


def test_empty_steps_collection_is_rejected_before_side_effects(
    tmp_path: Path,
) -> None:
    """An empty ``Steps`` value (legal to construct) is rejected by preflight."""
    probe = BackendProbe()
    invoker = FakeInvoker(step_scripts())
    ctx = session_for(invoker, probe)
    with pytest.raises(InvalidConfigurationError, match="at least one"):
        ctx.tools.convert.run(Steps(configs=[], step_keys=[], provenance={}))
    assert probe.calls == 0
    assert invoker.submissions == []


def test_differing_output_paths_are_rejected_in_sequences_and_steps(
    tmp_path: Path,
) -> None:
    """Every step must write the one shared output path, before effects."""
    probe = BackendProbe()
    invoker = FakeInvoker(step_scripts())
    ctx = session_for(invoker, probe)

    with pytest.raises(InvalidConfigurationError, match="output path"):
        ctx.tools.convert.run(
            [convert_config(), convert_config(output="/data/out/other")]
        )
    with pytest.raises(InvalidConfigurationError, match="output path"):
        ctx.tools.convert.run(
            keyed_steps(
                "k0",
                "k1",
                patches={
                    "k0": {"output": "/data/out/roar"},
                    "k1": {"output": "/data/out/other"},
                },
            )
        )
    assert probe.calls == 0
    assert invoker.submissions == []
    assert not (tmp_path / "state").exists()


@pytest.mark.parametrize(
    ("steps_input", "error_type"),
    [
        ("convert", InvalidConfigurationError),
        (b"convert", InvalidConfigurationError),
        (7, ValueError),
        (None, ValueError),
        (object(), ValueError),
        ([convert_config(), object()], ValueError),
        ({"output": "/data/out/roar"}, ValueError),
    ],
    ids=[
        "string",
        "bytes",
        "int",
        "none",
        "bare-object",
        "list-with-object",
        "mapping",
    ],
)
def test_non_config_inputs_are_rejected_with_clear_errors(
    tmp_path: Path, steps_input: Any, error_type: type[Exception]
) -> None:
    """Non-config values fail naming the offending type, never as fields.

    A string is a character sequence, so it is rejected by name (the
    coordinator's own shape error) rather than exploded into
    per-character steps; a bare non-config value or a foreign sequence
    entry is one rejected step naming its position and type, not a
    sequence of its fields.
    """
    probe = BackendProbe()
    invoker = FakeInvoker(step_scripts())
    ctx = session_for(invoker, probe)
    with pytest.raises(error_type):
        ctx.tools.convert.run(steps_input)  # type: ignore[arg-type]
    assert probe.calls == 0
    assert invoker.submissions == []
    assert not (tmp_path / "state").exists()


def test_steps_input_preserves_facade_keys_and_provenance(tmp_path: Path) -> None:
    """A facade-shaped ``Steps`` keeps its keys and provenance verbatim.

    The record shape here is exactly what the GWAS facade hands a
    tool handle: human-readable batcher keys over one tool's own configs
    and a ``{"strategy": ..., "options": ...}`` provenance mapping, in this
    case over convert configs -- the handles are tool-specific but the
    coordination beneath them is tool-agnostic.
    """
    steps = keyed_steps(
        "chrom-chr1",
        "chrom-chr2",
        patches={
            "chrom-chr1": {"chromosomes": [_CHROMOSOMES[0]]},
            "chrom-chr2": {"chromosomes": [_CHROMOSOMES[1]]},
        },
        provenance={"strategy": "chromosomes", "options": {"chroms_per_batch": 1}},
    )
    run, invoker = run_executor(
        tmp_path,
        steps,
        step_scripts(**{"chrom-chr1": True, "chrom-chr2": True}),
    )
    assert run.status is ToolRunStatus.SUCCEEDED
    assert [step.step_key for step in run.steps] == ["chrom-chr1", "chrom-chr2"]
    assert dict(run.provenance) == {
        "strategy": "chromosomes",
        "options": {"chroms_per_batch": 1},
    }
    assert [command.step_key for command in invoker.submissions] == [
        "chrom-chr1",
        "chrom-chr2",
    ]
    # each planned step carries its own complete patched config
    for step in run.steps:
        derived = ConvertConfig(**thaw(step.tool_config))
        assert derived.chromosomes == (
            [_CHROMOSOMES[0]] if step.step_key.endswith("chr1") else [_CHROMOSOMES[1]]
        )


def test_gwas_batching_facade_split_runs_through_the_gwas_handle(
    tmp_path: Path,
) -> None:
    """The real GWAS facade output runs verbatim through the handle.

    ``GwasBatching.split`` is the config-to-``Steps`` facade the session
    surface exists for: its result needs no execution-specific batching
    keyword -- ``run(steps)`` plans the batcher's human-readable keys,
    records the facade provenance in the v2 plan, and renders each step's
    argv from that step's own generated config tokens.
    """
    config = gwas_config()
    steps = GwasBatching(
        sample_sets_per_batch=1,
        phenotypes_per_batch=1,
        chroms_per_batch=1,
    ).split(config)
    keys = list(steps.step_keys)
    # 1 sample set x 2 single-trait phenotype chunks x 1 chromosome.
    assert len(keys) == 2
    assert [derived.phenotypes for derived in steps] == [["height"], ["bmi"]]

    run, invoker = run_executor(
        tmp_path,
        steps,
        step_scripts(**{key: True for key in keys}),
    )

    assert run.status is ToolRunStatus.SUCCEEDED
    assert run.tool_name == "gwas"
    assert [step.step_key for step in run.steps] == keys
    assert dict(run.provenance) == {
        "strategy": "gwas",
        "options": {
            "sample_sets_per_batch": 1,
            "phenotypes_per_batch": 1,
            "chroms_per_batch": 1,
            "fit_batch_to_instance": False,
            "phenotypes_per_core": 1,
            "min_phenotype_batch_size": 1,
            "chromosome_modifiers": None,
            "min_fallback_vcpus": 8,
        },
    }
    assert [command.step_key for command in invoker.submissions] == keys
    for command, derived, step in zip(
        invoker.submissions, steps, run.steps, strict=True
    ):
        # argv carries the plan's derived per-step identity: the owned config
        # (this facade's own config plus one generated run id) rendered.
        owned = GwasConfig(**thaw(step.tool_config))
        assert command.argv == ("fake-empiroar", *owned.to_cli_tokens())
        assert owned.to_cli_tokens() != derived.to_cli_tokens()

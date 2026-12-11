"""Versioned JSON serialization contracts for ``ToolRunSpec``.

These tests pin the strict, pickle-free serialization contract:

- one parametrized round trip over the four serializable shapes (unbatched
  without an invoker, batched GWAS, a captured subprocess invoker, a
  captured GCP Batch invoker), each traveling through plain
  ``json.loads(json.dumps(...))`` with an empty ``PATH`` -- the subprocess
  case alone supplies one real temporary executable, showing invoker-less
  specs never resolve a binary;
- one execution test: a restored spec runs through the same execution path
  as any spec with an explicit invoker and produces one run;
- one parametrized rejection test: unknown ``schema_version``, unknown
  ``tool_name``, an extra outer key, and batching on a non-GWAS tool all
  fail before any state or credentials;
- one unsupported-type test: ``to_dict`` rejects an in-memory backend and
  subclasses of every otherwise serializable built-in invoker/backend,
  raising ``TypeError`` that names the concrete class so custom behavior is
  never silently decoded as its base;
- focused malformed generated-config and batching-options cases use the
  documented ``InvalidConfigurationError`` decode contract.

Generated configs compare by identity, so the round trip compares the
restored spec's own ``to_dict()`` document and the components of
``planned_steps()`` -- configs through their ``to_dict()`` forms, the step
keys, and the provenance -- rather than raw config equality. The fake
invoker here is deliberately small and local to this module (test modules
must not import one another); scheduler behavior stays pinned in
``tests/tool_executor/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from empiroar.core import WgrConfig
from empiroar.results import RoarDataset, open_results
from empiroar.workflows import (
    InMemoryRunStateBackend,
    JsonRunStateBackend,
    SessionContext,
)
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.invokers.gcp.batch import (
    GcpBatchInvoker,
    GcpBatchOverrides,
)
from empiroar.workflows.invokers.interfaces import InvocationHandle
from empiroar.workflows.invokers.local.subprocess import SubprocessInvoker
from empiroar.workflows.model import (
    InvocationContext,
    InvocationResult,
    InvocationStatus,
    JSONValue,
    ToolCommand,
    ToolRunStatus,
)
from empiroar.workflows.specs import ToolRunSpec

#: Complete settings for one PLINK-to-ROAR convert, the smallest complete
#: generated config (the same shape the session suite drives).
CONVERT_SETTINGS: dict[str, Any] = {
    "output": "/data/out/roar",
    "bed": "/data/cohort.bed",
    "bim": "/data/cohort.bim",
    "fam": "/data/cohort.fam",
    "threads": 1,
}

#: Complete settings for one batchable GWAS config: two explicit sample
#: sets, phenotypes, and chromosomes -- sized so a ``chroms_per_batch=1``
#: split yields four steps.
GWAS_BATCHING_SETTINGS: dict[str, Any] = {
    "genetic_data": "/data/genetic.roar",
    "phenotype_data": "/data/phenotypes.parquet",
    "output": "/data/out/gwas",
    "phenotypes": ["height", "bmi"],
    "sample_set": {
        "alpha": "/data/alpha.samples",
        "beta": "/data/beta.samples",
    },
    "target_chromosomes": ["1", "2"],
    "write_mode": "error-if-exists",
}

#: Complete settings for one per-chromosome variant-qc step with named
#: sample sets, the shape a list-of-configs scatter submits.
VARIANT_QC_SETTINGS: dict[str, Any] = {
    "genetic_data": "/data/genetic.roar",
    "output": "/data/out/variant_qc",
    "sample_set": {
        "EUR": "/data/eur.samples",
        "AFR": "/data/afr.samples",
    },
    "chromosomes": ["chr21"],
    "write_mode": "append-skip-existing",
}

#: The exact outer key set every serialized spec document carries.
DOCUMENT_KEYS = {
    "schema_version",
    "tool_name",
    "config",
    "batching",
    "invoker",
    "state_backend",
}

_SUCCEEDED = InvocationResult(status=InvocationStatus.SUCCEEDED, exit_code=0)


def test_reader_input_provenance_round_trips_through_spec_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Serialization preserves references, not just the resolved input paths.

    Args:
        tmp_path: Isolated reader and state locations.
        monkeypatch: Clear PATH to prove serialization needs no CLI binary.
    """
    raw = RoarDataset.from_path(str(tmp_path / "raw"))
    loco_path = tmp_path / "loco"
    loco_path.mkdir()
    loco = open_results(WgrConfig.tool(), str(loco_path), run_id="native-upstream")
    monkeypatch.setenv("PATH", "")
    ctx = SessionContext(state_backend=JsonRunStateBackend(str(tmp_path / "state")))
    spec = ctx.tools.gwas(
        **{
            **GWAS_BATCHING_SETTINGS,
            "genetic_data": raw,
            "loco_root": loco,
        }
    ).batched(chroms_per_batch=1)
    expected = {
        "genetic_data": raw.__empiroar_input__(),
        "loco_root": loco.__empiroar_input__(),
    }
    document = json.loads(json.dumps(spec.to_dict(), allow_nan=False))
    assert document["config"]["input_provenance"] == expected
    restored = ToolRunSpec.from_dict(document)
    assert restored.to_dict() == document
    for step in restored.planned_steps():
        assert step.input_provenance == expected


class _CustomSubprocessInvoker(SubprocessInvoker):
    """Concrete local-invoker subtype that has no closed JSON decoder."""


class _CustomGcpBatchInvoker(GcpBatchInvoker):
    """Concrete GCP-invoker subtype that has no closed JSON decoder."""


class _CustomJsonRunStateBackend(JsonRunStateBackend):
    """Concrete durable-backend subtype that has no closed JSON decoder."""


class _FakeHandle:
    """Fake-invoker handle exposing only the executor-facing identity."""

    __slots__ = ("key",)

    def __init__(self, key: str) -> None:
        self.key = key

    @property
    def backend_id(self) -> str | None:
        return None

    @property
    def process_id(self) -> int | None:
        return None


class _SucceedingInvoker:
    """Minimal recording invoker whose every submitted step succeeds.

    The serialization suite's local counterpart of the session suite's
    fake: one executable string, every step reporting ``SUCCEEDED`` on its
    first poll. Only the resolved invoker ever records a submission, so the
    execution test can observe that the restored spec executed.
    """

    def __init__(self) -> None:
        self.submissions: list[ToolCommand] = []

    @property
    def executable(self) -> str:
        return "fake-empiroar-serialization"

    def submit(self, command: ToolCommand, context: InvocationContext) -> _FakeHandle:
        self.submissions.append(command)
        return _FakeHandle(command.step_key)

    def poll(self, handle: InvocationHandle) -> InvocationStatus:
        return InvocationStatus.SUCCEEDED

    def result(self, handle: InvocationHandle) -> InvocationResult | None:
        return _SUCCEEDED

    def cancel(self, handle: InvocationHandle, *, force: bool = False) -> None:
        raise AssertionError("the serialization suite never drives cancellation")

    def to_config(self) -> dict[str, JSONValue]:
        return {"empiroar_binary": self.executable}


# ---------------------------------------------------------------------------
# round trip: every serializable shape through plain JSON
# ---------------------------------------------------------------------------


def _round_trip_spec(
    case: str, context: SessionContext, tmp_path: Path
) -> ToolRunSpec[Any, Any]:
    """Build the spec one round-trip case serializes.

    Args:
        case: One of the serializable shapes: ``unbatched-no-invoker``,
            ``unbatched-variant-qc``, ``batched-gwas``, ``subprocess-invoker``,
            ``google-invoker``.
        context: The JSON-backed session whose backend every spec snapshots.
        tmp_path: The test's temporary directory; the subprocess case records
            one real executable under it (by absolute path, so the empty
            ``PATH`` never matters).

    Returns:
        The frozen spec for the case.
    """
    if case == "unbatched-no-invoker":
        return context.tools.convert(**CONVERT_SETTINGS)
    if case == "unbatched-variant-qc":
        return context.tools.variant_qc(**VARIANT_QC_SETTINGS)
    if case == "batched-gwas":
        return context.tools.gwas(**GWAS_BATCHING_SETTINGS).batched(chroms_per_batch=1)
    if case == "subprocess-invoker":
        binary = tmp_path / "recorded-empiroar"
        binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        binary.chmod(0o755)
        return context.tools.convert(**CONVERT_SETTINGS).with_invoker(
            SubprocessInvoker(
                empiroar_binary=str(binary),
                grace_seconds=0.25,
                workspace_dir=tmp_path / "recorded-workspaces",
            )
        )
    # google-invoker: explicit region and machine settings, so neither
    # gcloud region discovery nor any credential is consulted anywhere in
    # the round trip (the client stays lazy until a real submission).
    return context.tools.convert(**CONVERT_SETTINGS).with_invoker(
        GcpBatchInvoker(
            overrides=GcpBatchOverrides(
                project_id="analysis-project",
                docker_image=(
                    "us-central1-docker.pkg.dev/analysis-project/empiroar-repo/"
                    "empiroar:sha-0123456789abcdef"
                ),
            ),
            region="us-central1",
            machine_type="n2-standard-8",
        )
    )


@pytest.mark.parametrize(
    "case",
    [
        "unbatched-no-invoker",
        "unbatched-variant-qc",
        "batched-gwas",
        "subprocess-invoker",
        "google-invoker",
    ],
)
def test_to_dict_from_dict_round_trips_through_plain_json(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every serializable spec survives a strict JSON document round trip.

    The empty ``PATH`` covers the whole test -- only the subprocess case
    supplies one real temporary executable -- so the round trip itself
    needs no binary: ``invoker=None`` stays unresolved and the GCP
    invoker decodes without credentials. Each case travels through
    ``json.loads(json.dumps(...))``, decodes back into a spec, re-serializes
    to the same document, and plans the same steps (configs, keys,
    provenance).
    """
    monkeypatch.setenv("PATH", str(tmp_path))
    context = SessionContext(state_backend=JsonRunStateBackend(str(tmp_path / "state")))
    spec = _round_trip_spec(case, context, tmp_path)

    document = spec.to_dict()
    assert set(document) == DOCUMENT_KEYS
    assert document["schema_version"] == 1

    as_json = json.loads(json.dumps(document))
    restored = ToolRunSpec.from_dict(as_json)

    assert restored.to_dict() == as_json

    original_steps = spec.planned_steps()
    restored_steps = restored.planned_steps()
    assert [step.to_dict() for step in original_steps.configs] == [
        step.to_dict() for step in restored_steps.configs
    ]
    assert original_steps.step_keys == restored_steps.step_keys
    assert original_steps.provenance == restored_steps.provenance


def test_gwas_batching_fit_fields_round_trip_at_schema_version_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    context = SessionContext(state_backend=JsonRunStateBackend(str(tmp_path / "state")))
    spec = context.tools.gwas(**GWAS_BATCHING_SETTINGS).batched(
        chroms_per_batch=1,
        fit_batch_to_instance=True,
        phenotypes_per_core=2,
        min_phenotype_batch_size=3,
        chromosome_modifiers={"chr1": 3.2, "22": 1.5},
        min_fallback_vcpus=16,
    )

    document = spec.to_dict()
    assert document["schema_version"] == 1
    options = document["batching"]["options"]
    assert options["fit_batch_to_instance"] is True
    assert options["phenotypes_per_core"] == 2
    assert options["min_phenotype_batch_size"] == 3
    assert options["chromosome_modifiers"] == {"chr1": 3.2, "22": 1.5}
    assert options["min_fallback_vcpus"] == 16

    restored = ToolRunSpec.from_dict(json.loads(json.dumps(document)))
    assert restored.to_dict() == json.loads(json.dumps(document))
    assert restored.planned_steps().provenance == spec.planned_steps().provenance


def test_old_gwas_batching_dumps_without_fit_keys_still_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    context = SessionContext(state_backend=JsonRunStateBackend(str(tmp_path / "state")))
    spec = context.tools.gwas(**GWAS_BATCHING_SETTINGS).batched(chroms_per_batch=1)
    document = spec.to_dict()
    for key in (
        "fit_batch_to_instance",
        "phenotypes_per_core",
        "min_phenotype_batch_size",
        "chromosome_modifiers",
        "min_fallback_vcpus",
    ):
        document["batching"]["options"].pop(key, None)

    restored = ToolRunSpec.from_dict(document)
    options = restored.to_dict()["batching"]["options"]
    assert options["fit_batch_to_instance"] is False
    assert options["phenotypes_per_core"] == 1
    assert options["min_phenotype_batch_size"] == 1
    assert options["chromosome_modifiers"] is None
    assert options["min_fallback_vcpus"] == 8
    assert document["schema_version"] == 1


# ---------------------------------------------------------------------------
# restored specs execute
# ---------------------------------------------------------------------------


def test_a_restored_spec_executes_and_produces_one_run(tmp_path: Path) -> None:
    """A decoded spec runs through the same execution path as any spec.

    The reconstructed ``JsonRunStateBackend`` is the run's backend, so the
    run lands in the same state root the original session owns: executing
    the restored spec with one explicit invoker produces exactly one
    succeeded run, discoverable through that session.
    """
    context = SessionContext(state_backend=JsonRunStateBackend(str(tmp_path / "state")))
    spec = context.tools.convert(**CONVERT_SETTINGS)

    restored = ToolRunSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    invoker = _SucceedingInvoker()

    run = restored.run(invoker=invoker)

    assert run.status is ToolRunStatus.SUCCEEDED
    assert len(invoker.submissions) == 1
    assert [saved.run_id for saved in context.list_runs()] == [run.run_id]


# ---------------------------------------------------------------------------
# strict decoding: rejections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mutation",
    ["schema-version", "tool-name", "extra-key", "batching-non-gwas"],
)
def test_from_dict_rejects_unknown_and_mismatched_documents(
    mutation: str, tmp_path: Path
) -> None:
    """Decoding fails closed on version, identity, shape, and tool rules.

    Every rejection happens during decode -- before any run state is
    created and before any credential could be consulted: an unknown
    schema version, a tool name outside the closed registry, an extra
    outer key, and batching recorded on a tool that has none (convert) all
    raise the configuration error.
    """
    context = SessionContext(state_backend=JsonRunStateBackend(str(tmp_path / "state")))
    document = json.loads(
        json.dumps(context.tools.convert(**CONVERT_SETTINGS).to_dict())
    )

    if mutation == "schema-version":
        document["schema_version"] = 2
    elif mutation == "tool-name":
        document["tool_name"] = "not-a-generated-tool"
    elif mutation == "extra-key":
        document["unexpected"] = None
    else:
        document["batching"] = {
            "type": "GwasBatching",
            "options": {"chroms_per_batch": 1},
        }

    with pytest.raises(InvalidConfigurationError):
        ToolRunSpec.from_dict(document)


@pytest.mark.parametrize("malformed_part", ["generated-config", "batching-options"])
def test_from_dict_normalizes_constructor_rejections(
    malformed_part: str, tmp_path: Path
) -> None:
    """Malformed generated and batching values use the documented error type.

    Args:
        malformed_part: The constructor-backed document entry to corrupt.
        tmp_path: Temporary root for the spec's durable state backend.
    """
    context = SessionContext(state_backend=JsonRunStateBackend(str(tmp_path / "state")))
    if malformed_part == "generated-config":
        document = context.tools.convert(**CONVERT_SETTINGS).to_dict()
        document["config"]["not_a_generated_field"] = True
    else:
        document = context.tools.gwas(**GWAS_BATCHING_SETTINGS).batched().to_dict()
        document["batching"]["options"]["not_a_batching_field"] = True

    with pytest.raises(
        InvalidConfigurationError, match=malformed_part.replace("-", " ")
    ):
        ToolRunSpec.from_dict(document)


# ---------------------------------------------------------------------------
# unsupported concrete types
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("unsupported_kind", "concrete_type"),
    [
        ("in-memory-backend", "InMemoryRunStateBackend"),
        ("json-backend-subclass", "_CustomJsonRunStateBackend"),
        ("subprocess-invoker-subclass", "_CustomSubprocessInvoker"),
        ("google-invoker-subclass", "_CustomGcpBatchInvoker"),
    ],
)
def test_to_dict_rejects_unsupported_concrete_types(
    unsupported_kind: str, concrete_type: str, tmp_path: Path
) -> None:
    """Only exact built-in types serialize through the closed decoders.

    Args:
        unsupported_kind: Unsupported backend or invoker shape to attach.
        concrete_type: Concrete class name the rejection must identify.
        tmp_path: Temporary root and executable location for local invokers.

    In-memory state is process-local, while a subclass may override behavior
    that decoding as its built-in base would silently discard. ``to_dict``
    therefore rejects both and names the concrete type.
    """
    if unsupported_kind == "in-memory-backend":
        context = SessionContext(state_backend=InMemoryRunStateBackend())
    elif unsupported_kind == "json-backend-subclass":
        context = SessionContext(
            state_backend=_CustomJsonRunStateBackend(str(tmp_path / "state"))
        )
    else:
        context = SessionContext(
            state_backend=JsonRunStateBackend(str(tmp_path / "state"))
        )
    spec = context.tools.convert(**CONVERT_SETTINGS)

    if unsupported_kind == "subprocess-invoker-subclass":
        binary = tmp_path / "empiroar"
        binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        binary.chmod(0o755)
        spec = spec.with_invoker(_CustomSubprocessInvoker(str(binary)))
    elif unsupported_kind == "google-invoker-subclass":
        spec = spec.with_invoker(
            _CustomGcpBatchInvoker(
                overrides=GcpBatchOverrides(
                    project_id="analysis-project", docker_image="example/image:tag"
                ),
                region="us-central1",
                machine_type="n2-standard-8",
            )
        )

    with pytest.raises(TypeError, match=concrete_type):
        spec.to_dict()

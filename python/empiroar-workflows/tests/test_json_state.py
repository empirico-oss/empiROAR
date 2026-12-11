"""JSON run-state codec, persistence, corruption, and active-read tests.

The JSON repository is the default durable implementation: one versioned
deterministic ``run.json`` plus one document per planned step, replaced
atomically through a reserved temporary directory and directory-synced where
the platform supports it.

Behavioral tests use real temporary directories; only the narrow atomic-write
and directory-sync helpers are monkeypatched to open deterministic failure
windows.
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import threading
from collections.abc import Mapping
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

import pytest
from upath import UPath

from empiroar.workflows import state
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.model import (
    InvocationError,
    InvocationStatus,
    JSONValue,
    PlannedStep,
    StepSnapshot,
    StepTransition,
    ToolCommand,
    ToolExecutionPlan,
    ToolRunStatus,
)
from empiroar.workflows.state import (
    SCHEMA_VERSION,
    JsonRunStateBackend,
    JsonRunStateReader,
    JsonRunStateRepository,
    decode_plan_document,
    decode_step_snapshot,
    encode_plan_document,
    encode_step_document,
)
from empiroar.workflows.utils import decode_step_key, encode_step_key

FIXED_NOW = datetime(2026, 9, 16, 20, 30, 45, tzinfo=timezone.utc)

ALL_STATUSES = tuple(InvocationStatus)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def fixed_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Freeze the repository clock so documents are byte-deterministic."""
    monkeypatch.setattr(state, "_utc_now", lambda: FIXED_NOW)


def make_plan(
    run_id: str = "run-1",
    steps: tuple[str, ...] = ("step-a", "step-b"),
    provenance: Mapping[str, JSONValue] | None = None,
) -> ToolExecutionPlan:
    """Build one v2 plan, defaulting to GWAS-facade step-derivation provenance.

    ``provenance`` overrides let codec tests pin both on-disk encodings: the
    raw ``{}`` record of caller-supplied configs and the facade record that
    names the strategy plus its JSON-compatible options.
    """
    return ToolExecutionPlan(
        run_id=run_id,
        tool_name="gwas",
        output_path="/data/results",
        provenance=provenance
        if provenance is not None
        else {
            "strategy": "gwas",
            "options": {
                "sample_sets_per_batch": 2,
                "phenotypes_per_batch": 7,
                "chroms_per_batch": 3,
                "axes": ["sample_set", "phenotypes", "target_chromosomes"],
                "nested": {
                    "enabled": True,
                    "count": 3,
                    "ratio": 0.5,
                    "empty": None,
                    "items": [1, "two", False],
                },
                "unicode": "kötőség",
            },
        },
        invoker_type="subprocess",
        invoker_config={"executable": "empiroar"},
        steps=tuple(
            PlannedStep(
                step_key=key,
                tool_config={"input": f"/data/{key}", "flags": [1, 2], "on": True},
                command=ToolCommand(
                    step_key=key,
                    argv=("empiroar", "gwas", f"--input=/data/{key}"),
                    env={"EMPIROAR_LOG_LEVEL": "INFO", "közös": "érték"},
                ),
            )
            for key in steps
        ),
    )


def make_transition(
    status: InvocationStatus, timestamp: datetime = FIXED_NOW, **evidence: Any
) -> StepTransition:
    return StepTransition(status=status, timestamp=timestamp, **evidence)


def initialize_repo(
    directory: Path,
    plan: ToolExecutionPlan | None = None,
) -> JsonRunStateRepository:
    repo = JsonRunStateRepository(str(directory))
    repo.initialize(plan or make_plan())
    return repo


def read_document(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    return document


def _status_snapshot(status: InvocationStatus) -> StepSnapshot:
    """A coherent, accumulated snapshot whose step sits exactly at ``status``.

    Earlier statuses leave their timestamps and evidence so every codec
    round trip reconstructs a status together with its whole progression.
    """
    plan = make_plan()
    step = plan.steps[0]
    shared = {
        "run_id": plan.run_id,
        "step_key": step.step_key,
        "tool_name": plan.tool_name,
        "tool_config": step.tool_config,
        "command": step.command,
        "output_path": plan.output_path,
    }
    if status is InvocationStatus.QUEUED:
        return StepSnapshot(
            status=InvocationStatus.QUEUED,
            queued_at=FIXED_NOW - timedelta(seconds=10),
            **shared,
        )
    submitted = StepSnapshot(
        status=InvocationStatus.SUBMITTED,
        queued_at=FIXED_NOW - timedelta(seconds=10),
        backend_id="backend-7",
        process_id=1234,
        submitted_at=FIXED_NOW - timedelta(seconds=9),
        **shared,
    )
    if status is InvocationStatus.SUBMITTED:
        return submitted
    running = StepSnapshot(
        status=InvocationStatus.RUNNING,
        queued_at=FIXED_NOW - timedelta(seconds=10),
        backend_id="backend-7",
        process_id=1234,
        submitted_at=FIXED_NOW - timedelta(seconds=9),
        running_at=FIXED_NOW - timedelta(seconds=8),
        **shared,
    )
    if status is InvocationStatus.RUNNING:
        return running
    terminal = {
        "queued_at": FIXED_NOW - timedelta(seconds=10),
        "backend_id": "backend-7",
        "process_id": 1234,
        "submitted_at": FIXED_NOW - timedelta(seconds=9),
        "running_at": FIXED_NOW - timedelta(seconds=8),
        "duration_seconds": 1.25,
        "stdout_location": "/logs/out.log",
        "stderr_location": "/logs/err.log",
        **shared,
    }
    if status is InvocationStatus.SUCCEEDED:
        return StepSnapshot(
            status=InvocationStatus.SUCCEEDED,
            exit_code=0,
            succeeded_at=FIXED_NOW,
            **terminal,
        )
    if status is InvocationStatus.FAILED:
        return StepSnapshot(
            status=InvocationStatus.FAILED,
            exit_code=3,
            failed_at=FIXED_NOW,
            error=InvocationError("OSError", "no space left", errno=28),
            **terminal,
        )
    if status is InvocationStatus.CANCELLED:
        return StepSnapshot(
            status=InvocationStatus.CANCELLED,
            termination_signal=15,
            cancelled_at=FIXED_NOW,
            error=InvocationError("Cancelled", "cancelled by operator"),
            **terminal,
        )
    return StepSnapshot(
        status=InvocationStatus.UNKNOWN,
        unknown_at=FIXED_NOW,
        error=InvocationError("StateLoss", "outcome is ambiguous"),
        **terminal,
    )


MANIFEST_KEYS = {
    "schema_version",
    "run_id",
    "tool_name",
    "output_path",
    "provenance",
    "invoker_type",
    "invoker_config",
    "steps",
}

STEP_DOCUMENT_KEYS = {
    "schema_version",
    "run_id",
    "step_key",
    "status",
    "queued_at",
    "submitted_at",
    "running_at",
    "succeeded_at",
    "failed_at",
    "cancelled_at",
    "unknown_at",
    "backend_id",
    "process_id",
    "exit_code",
    "termination_signal",
    "duration_seconds",
    "stdout_location",
    "stderr_location",
    "error",
    "backend_started_at",
    "backend_finished_at",
    "backend_updated_at",
}

#: The exact key set of a version-2 step document: the version-3 set minus
#: the backend timing evidence fields.
STEP_DOCUMENT_KEYS_V2 = STEP_DOCUMENT_KEYS - {
    "backend_started_at",
    "backend_finished_at",
    "backend_updated_at",
}


# ---------------------------------------------------------------------------
# Codecs
# ---------------------------------------------------------------------------


class TestPlanCodec:
    """Exact schema-versioned document shapes and their codec round trips."""

    def test_run_document_has_exact_versioned_shape(self, fixed_clock: None) -> None:
        document = encode_plan_document(make_plan())
        assert set(document) == MANIFEST_KEYS
        assert document["schema_version"] == SCHEMA_VERSION == 3
        steps = document["steps"]
        assert isinstance(steps, list) and len(steps) == 2
        for entry in steps:
            assert set(entry) == {"step_key", "tool_config", "command"}
            assert set(entry["command"]) == {"argv", "env"}

    def test_run_document_round_trip_preserves_every_field(
        self, fixed_clock: None
    ) -> None:
        plan = make_plan()
        decoded = decode_plan_document(encode_plan_document(plan))
        assert decoded.run_id == plan.run_id
        assert decoded.tool_name == plan.tool_name
        assert decoded.output_path == plan.output_path
        assert state._thaw_json(decoded.provenance) == plan.provenance
        assert decoded.invoker_type == plan.invoker_type
        assert state._thaw_json(decoded.invoker_config) == plan.invoker_config
        assert [step.step_key for step in decoded.steps] == [
            step.step_key for step in plan.steps
        ]
        for decoded_step, step in zip(decoded.steps, plan.steps):
            assert state._thaw_json(decoded_step.tool_config) == dict(step.tool_config)
            assert decoded_step.command.argv == step.command.argv
            assert dict(decoded_step.command.env) == dict(step.command.env)
            assert isinstance(decoded_step.command.argv, tuple)
            with pytest.raises(TypeError):
                decoded_step.tool_config["x"] = 1  # type: ignore[index]

    def test_raw_provenance_round_trips(self, fixed_clock: None) -> None:
        """A raw-input plan persists its provenance as exactly ``{}``.

        The v2 encoding makes provenance a required on-disk mapping: raw
        caller configs record the empty mapping, never a null or absent key,
        so the exact-key manifest contract stays unambiguous.
        """
        plan = make_plan(provenance={})
        document = encode_plan_document(plan)
        assert document["provenance"] == {}
        decoded = decode_plan_document(document)
        assert dict(decoded.provenance) == {}
        assert [step.step_key for step in decoded.steps] == [
            step.step_key for step in plan.steps
        ]
        for decoded_step, step in zip(decoded.steps, plan.steps):
            assert state._thaw_json(decoded_step.tool_config) == dict(step.tool_config)
            assert decoded_step.command == step.command

    def test_gwas_facade_provenance_round_trips(self, fixed_clock: None) -> None:
        """A facade-split plan records the strategy and its options verbatim.

        The GWAS batching facade owns ``{"strategy": "gwas", "options":
        <JSON-compatible GwasBatching dump>}``; the codec persists the record
        as one JSON object and restores it without reinterpreting any option.
        """
        options = {
            "sample_sets_per_batch": 1,
            "phenotypes_per_batch": 100,
            "chroms_per_batch": 1,
        }
        record = cast(Mapping[str, JSONValue], {"strategy": "gwas", "options": options})
        plan = make_plan(provenance=record)
        document = encode_plan_document(plan)
        assert document["provenance"] == {"strategy": "gwas", "options": options}
        decoded = decode_plan_document(document)
        assert state._thaw_json(decoded.provenance) == {
            "strategy": "gwas",
            "options": options,
        }

    def test_v1_manifest_is_rejected_as_an_unsupported_version(
        self, fixed_clock: None
    ) -> None:
        """A schema-version-1 manifest fails closed, never silently decodes.

        The v1 manifest carries the removed ``results_kind``,
        ``base_tool_config``, and ``batcher_config`` keys; the version check
        must reject it by name rather than let the key-set mismatch produce
        an ambiguous corruption error.
        """
        v1_document = {
            "schema_version": 1,
            "run_id": "run-1",
            "tool_name": "gwas",
            "results_kind": "gwas",
            "output_path": "/data/results",
            "base_tool_config": {"genetic_data": "/data/genotypes"},
            "batcher_config": {},
            "invoker_type": "subprocess",
            "invoker_config": {"executable": "empiroar"},
            "steps": [
                {
                    "step_key": "step-a",
                    "tool_config": {"input": "/data/step-a"},
                    "command": {"argv": ["empiroar"], "env": {}},
                }
            ],
        }
        with pytest.raises(RuntimeError, match="schema version 1"):
            decode_plan_document(v1_document)
        # The same version gate rejects a v2-shaped document stamped v1.
        downgraded = encode_plan_document(make_plan())
        downgraded["schema_version"] = 1
        with pytest.raises(RuntimeError, match="schema version 1"):
            decode_plan_document(downgraded)

    def test_missing_manifest_fields_rejected(self, fixed_clock: None) -> None:
        """Each manifest field is required: removing any one fails closed."""
        document = encode_plan_document(make_plan())
        for field in sorted(MANIFEST_KEYS - {"schema_version"}):
            stripped = {key: value for key, value in document.items() if key != field}
            with pytest.raises(RuntimeError):
                decode_plan_document(stripped)

    def test_encoding_is_deterministic_and_sorted(self, fixed_clock: None) -> None:
        """Deterministic sorted encoding."""
        first_text = state._json_text(encode_plan_document(make_plan()))
        second_text = state._json_text(encode_plan_document(make_plan()))
        assert first_text == second_text
        parsed = json.loads(first_text)
        assert list(parsed) == sorted(parsed)
        for entry in parsed["steps"]:
            assert list(entry) == sorted(entry)
            assert list(entry["command"]) == sorted(entry["command"])


class TestStepCodec:
    """Exact schema-versioned document shapes and their codec round trips,
    including enums, UTC datetimes, tuples, and every evidence field."""

    def _terminal_snapshot(self) -> StepSnapshot:
        return _status_snapshot(InvocationStatus.FAILED)

    def test_step_document_has_exact_versioned_shape(self, fixed_clock: None) -> None:
        snapshot = self._terminal_snapshot()
        document = encode_step_document(snapshot)
        assert set(document) == STEP_DOCUMENT_KEYS
        assert document["schema_version"] == SCHEMA_VERSION
        assert document["status"] == "failed"
        assert document["queued_at"] == (FIXED_NOW - timedelta(seconds=10)).isoformat()
        assert document["failed_at"] == FIXED_NOW.isoformat()
        # Backend timing fields are always present as nullable values.
        assert document["backend_started_at"] is None
        assert document["backend_finished_at"] is None
        assert document["backend_updated_at"] is None

    def test_step_document_round_trip_reconstructs_snapshot(
        self, fixed_clock: None
    ) -> None:
        snapshot = self._terminal_snapshot()
        document = encode_step_document(snapshot)
        decoded = decode_step_snapshot(document, make_plan())
        assert decoded.run_id == snapshot.run_id
        assert decoded.step_key == snapshot.step_key
        assert decoded.tool_name == snapshot.tool_name
        assert decoded.status is InvocationStatus.FAILED
        assert decoded.output_path == snapshot.output_path
        assert dict(decoded.tool_config) == dict(snapshot.tool_config)
        assert decoded.command == snapshot.command
        assert decoded.queued_at == snapshot.queued_at
        assert decoded.submitted_at == snapshot.submitted_at
        assert decoded.running_at == snapshot.running_at
        assert decoded.failed_at == snapshot.failed_at
        assert decoded.succeeded_at is None
        assert decoded.cancelled_at is None
        assert decoded.unknown_at is None
        assert decoded.backend_id == "backend-7"
        assert decoded.process_id == 1234
        assert decoded.exit_code == 3
        assert decoded.termination_signal is None
        assert decoded.duration_seconds == pytest.approx(1.25)
        assert decoded.stdout_location == "/logs/out.log"
        assert decoded.stderr_location == "/logs/err.log"
        assert decoded.error == InvocationError("OSError", "no space left", errno=28)

    def test_queued_step_document_round_trips(self, fixed_clock: None) -> None:
        plan = make_plan()
        snapshot = StepSnapshot(
            run_id=plan.run_id,
            step_key="step-a",
            tool_name=plan.tool_name,
            status=InvocationStatus.QUEUED,
            tool_config=plan.steps[0].tool_config,
            command=plan.steps[0].command,
            output_path=plan.output_path,
            queued_at=FIXED_NOW,
        )
        decoded = decode_step_snapshot(encode_step_document(snapshot), plan)
        assert decoded.status is InvocationStatus.QUEUED
        assert decoded.error is None and decoded.exit_code is None

    def test_failed_round_trip_rejects_bare_string_status(
        self, fixed_clock: None
    ) -> None:
        document = encode_step_document(self._terminal_snapshot())
        document["status"] = "exploding"
        with pytest.raises(RuntimeError):
            decode_step_snapshot(document, make_plan())

    def test_failed_round_trip_rejects_naive_timestamp(self, fixed_clock: None) -> None:
        document = encode_step_document(self._terminal_snapshot())
        document["failed_at"] = "2026-09-16T20:30:45"
        with pytest.raises(RuntimeError):
            decode_step_snapshot(document, make_plan())

    def test_non_utc_timestamp_rejected(self, fixed_clock: None) -> None:
        document = encode_step_document(self._terminal_snapshot())
        document["failed_at"] = "2026-09-16T20:30:45+02:00"
        with pytest.raises(RuntimeError):
            decode_step_snapshot(document, make_plan())

    @pytest.mark.parametrize(
        "mutation",
        [
            {"schema_version": 99},
            {"schema_version": 1},
            {"schema_version": 0},
            {"schema_version": True},
            {"run_id": "other-run"},
            {"step_key": "not-a-planned-step"},
            {"exit_code": "3"},
            {"process_id": True},
            {"duration_seconds": -1.0},
            {"duration_seconds": float("nan")},
            {"duration_seconds": float("inf")},
            {"error": "exploded"},
            {"error": {"type_name": "E"}},
            {"backend_id": 9},
            {"backend_started_at": "2026-09-16T20:30:45"},
        ],
        ids=lambda mutation: repr(mutation),
    )
    def test_malformed_step_documents_fail_closed(
        self, fixed_clock: None, mutation: dict[str, Any]
    ) -> None:
        document = encode_step_document(self._terminal_snapshot())
        document.update(mutation)
        with pytest.raises(RuntimeError):
            decode_step_snapshot(document, make_plan())

    @pytest.mark.parametrize(
        "mutation",
        [
            {"schema_version": 99},
            {"schema_version": 1},
            {"schema_version": True},
            {"schema_version": 2.0},
            {"tool_name": ""},
            {"output_path": 3},
            {"provenance": ["not", "a", "mapping"]},
            {"steps": []},
            {"steps": make_plan().steps},  # PlannedStep objects, not documents
            {"tool_name": 5},
        ],
        ids=lambda mutation: repr(mutation),
    )
    def test_malformed_run_documents_fail_closed(
        self, fixed_clock: None, mutation: dict[str, Any]
    ) -> None:
        document = encode_plan_document(make_plan())
        document.update(mutation)
        with pytest.raises(RuntimeError):
            decode_plan_document(document)

    def test_unknown_document_field_rejected(self, fixed_clock: None) -> None:
        document = encode_plan_document(make_plan())
        document["surprise"] = True
        with pytest.raises(RuntimeError):
            decode_plan_document(document)

    @pytest.mark.parametrize(
        "status", ALL_STATUSES, ids=[member.value for member in ALL_STATUSES]
    )
    def test_step_document_round_trips_every_status_with_its_progression(
        self, fixed_clock: None, status: InvocationStatus
    ) -> None:
        snapshot = _status_snapshot(status)
        decoded = decode_step_snapshot(encode_step_document(snapshot), make_plan())
        assert decoded.status is status
        for field in (
            "queued_at",
            "submitted_at",
            "running_at",
            "succeeded_at",
            "failed_at",
            "cancelled_at",
            "unknown_at",
        ):
            assert getattr(decoded, field) == getattr(snapshot, field)
        for field in (
            "backend_id",
            "process_id",
            "exit_code",
            "termination_signal",
            "duration_seconds",
            "stdout_location",
            "stderr_location",
            "error",
        ):
            assert getattr(decoded, field) == getattr(snapshot, field)

    def test_decoded_values_are_detached_from_the_encoded_document(
        self, fixed_clock: None
    ) -> None:
        document = encode_plan_document(make_plan())
        decoded = decode_plan_document(document)
        document["provenance"]["options"]["nested"]["items"].append(99)
        document["steps"][0]["command"]["argv"].append("--injected")
        assert cast(Any, decoded.provenance)["options"]["nested"]["items"] == (
            1,
            "two",
            False,
        )
        assert "--injected" not in decoded.steps[0].command.argv


class TestBackendTimingCodec:
    """Version-3 backend timing fields round trip as independent evidence.

    Backend timing is typed like a timestamp (strict timezone-aware UTC or
    null) but ordered like evidence: no ordering is imposed between backend
    fields or against workflow observation timestamps, and a deliberately
    reversed execution interval remains readable.
    """

    def test_backend_timing_round_trips_with_observation_semantics(
        self, fixed_clock: None
    ) -> None:
        plan = make_plan()
        snapshot = StepSnapshot(
            run_id=plan.run_id,
            step_key="step-a",
            tool_name=plan.tool_name,
            status=InvocationStatus.SUCCEEDED,
            tool_config=plan.steps[0].tool_config,
            command=plan.steps[0].command,
            output_path=plan.output_path,
            queued_at=FIXED_NOW - timedelta(seconds=30),
            submitted_at=FIXED_NOW - timedelta(seconds=20),
            running_at=FIXED_NOW - timedelta(seconds=10),
            succeeded_at=FIXED_NOW,
            backend_started_at=FIXED_NOW - timedelta(seconds=12),
            backend_finished_at=FIXED_NOW - timedelta(seconds=15),
            backend_updated_at=FIXED_NOW - timedelta(seconds=19),
            duration_seconds=2.0,
        )
        decoded = decode_step_snapshot(encode_step_document(snapshot), plan)
        assert decoded.backend_started_at == FIXED_NOW - timedelta(seconds=12)
        assert decoded.backend_finished_at == FIXED_NOW - timedelta(seconds=15)
        assert decoded.backend_updated_at == FIXED_NOW - timedelta(seconds=19)
        assert decoded.timestamp_semantics == "observation"
        assert decoded.succeeded_at == FIXED_NOW

    def test_backend_timing_before_all_observations_is_readable_evidence(
        self, fixed_clock: None
    ) -> None:
        """Every backend timestamp may precede the whole workflow timeline."""
        plan = make_plan()
        snapshot = StepSnapshot(
            run_id=plan.run_id,
            step_key="step-a",
            tool_name=plan.tool_name,
            status=InvocationStatus.SUCCEEDED,
            tool_config=plan.steps[0].tool_config,
            command=plan.steps[0].command,
            output_path=plan.output_path,
            queued_at=FIXED_NOW,
            succeeded_at=FIXED_NOW,
            backend_finished_at=FIXED_NOW - timedelta(hours=2),
        )
        decoded = decode_step_snapshot(encode_step_document(snapshot), plan)
        assert decoded.backend_finished_at == FIXED_NOW - timedelta(hours=2)
        assert decoded.succeeded_at == FIXED_NOW

    def test_reversed_backend_interval_round_trips_unclamped(
        self, fixed_clock: None
    ) -> None:
        """A preserved inverted pair is evidence; decode never reorders it."""
        plan = make_plan()
        start = FIXED_NOW - timedelta(seconds=5)
        finish = FIXED_NOW - timedelta(seconds=25)
        snapshot = StepSnapshot(
            run_id=plan.run_id,
            step_key="step-a",
            tool_name=plan.tool_name,
            status=InvocationStatus.FAILED,
            tool_config=plan.steps[0].tool_config,
            command=plan.steps[0].command,
            output_path=plan.output_path,
            queued_at=FIXED_NOW - timedelta(seconds=30),
            failed_at=FIXED_NOW,
            exit_code=3,
            backend_started_at=start,
            backend_finished_at=finish,
        )
        decoded = decode_step_snapshot(encode_step_document(snapshot), plan)
        assert decoded.backend_started_at == start
        assert decoded.backend_finished_at == finish
        assert decoded.failed_at == FIXED_NOW

    @pytest.mark.parametrize(
        "mutation",
        [
            {"backend_finished_at": "2026-09-16T20:30:45"},
            {"backend_finished_at": "2026-09-16T20:30:45+02:00"},
            {"backend_updated_at": 7},
            {"backend_started_at": "not-a-timestamp"},
        ],
        ids=lambda mutation: repr(mutation),
    )
    def test_backend_timing_fields_are_strict_utc_strings_or_null(
        self, fixed_clock: None, mutation: dict[str, Any]
    ) -> None:
        document = encode_step_document(
            StepSnapshot(
                run_id="run-1",
                step_key="step-a",
                tool_name="gwas",
                status=InvocationStatus.FAILED,
                tool_config={"input": "/data/step-a"},
                command=make_plan().steps[0].command,
                output_path="/data/results",
                queued_at=FIXED_NOW,
                failed_at=FIXED_NOW,
                exit_code=3,
                backend_finished_at=FIXED_NOW,
            )
        )
        document.update(mutation)
        with pytest.raises(RuntimeError):
            decode_step_snapshot(document, make_plan())

    def test_v2_step_document_decodes_with_no_backend_evidence(
        self, fixed_clock: None
    ) -> None:
        """A version-2 document decodes to legacy_mixed semantics with the
        backend fields ``None`` and historical values preserved."""
        document = encode_step_document(_status_snapshot(InvocationStatus.FAILED))
        document["schema_version"] = 2
        for field in (
            "backend_started_at",
            "backend_finished_at",
            "backend_updated_at",
        ):
            document.pop(field)
        assert set(document) == STEP_DOCUMENT_KEYS_V2
        decoded = decode_step_snapshot(document, make_plan())
        assert decoded.status is InvocationStatus.FAILED
        assert decoded.backend_started_at is None
        assert decoded.backend_finished_at is None
        assert decoded.backend_updated_at is None
        assert decoded.timestamp_semantics == "legacy_mixed"
        assert decoded.failed_at == FIXED_NOW
        assert decoded.duration_seconds == pytest.approx(1.25)

    def test_v2_step_document_with_backend_fields_is_unknown_fields(
        self, fixed_clock: None
    ) -> None:
        document = encode_step_document(_status_snapshot(InvocationStatus.FAILED))
        document["schema_version"] = 2
        with pytest.raises(RuntimeError):
            decode_step_snapshot(document, make_plan())

    def test_step_version_must_agree_with_the_manifest_version(
        self, fixed_clock: None
    ) -> None:
        v2_document = encode_step_document(_status_snapshot(InvocationStatus.FAILED))
        v2_document["schema_version"] = 2
        for field in (
            "backend_started_at",
            "backend_finished_at",
            "backend_updated_at",
        ):
            v2_document.pop(field)
        v3_document = encode_step_document(_status_snapshot(InvocationStatus.FAILED))
        with pytest.raises(RuntimeError, match="does not match the plan's version"):
            decode_step_snapshot(v2_document, make_plan(), plan_version=3)
        with pytest.raises(RuntimeError, match="does not match the plan's version"):
            decode_step_snapshot(v3_document, make_plan(), plan_version=2)
        # Agreement in both directions decodes.
        assert (
            decode_step_snapshot(v3_document, make_plan(), plan_version=3).status
            is InvocationStatus.FAILED
        )
        assert (
            decode_step_snapshot(v2_document, make_plan(), plan_version=2).status
            is InvocationStatus.FAILED
        )

    def test_plan_document_accepts_version_two_manifests(
        self, fixed_clock: None
    ) -> None:
        document = encode_plan_document(make_plan())
        document["schema_version"] = 2
        assert decode_plan_document(document).run_id == "run-1"


class TestVersionFamilyReopen:
    """Load/reopen enforces one schema family per run, on disk.

    A fresh reader over a published run reloads the manifest and its step
    documents through one loader, so the family rule covers construction and
    every refresh. Version-2 families reopen with preserved values, no
    backend evidence, and legacy_mixed semantics; a mixed-version family
    fails closed.
    """

    def _terminal_failure_transition(self) -> StepTransition:
        return StepTransition(
            status=InvocationStatus.FAILED,
            timestamp=FIXED_NOW,
            backend_id="backend-7",
            process_id=1234,
            exit_code=2,
            duration_seconds=3.5,
            stdout_location="/logs/fail-out.log",
            stderr_location="/logs/fail-err.log",
            error=InvocationError("NativeFailure", "step failed"),
            backend_started_at=FIXED_NOW - timedelta(seconds=12),
            backend_finished_at=FIXED_NOW - timedelta(seconds=3),
            backend_updated_at=FIXED_NOW - timedelta(seconds=2),
        )

    def _rewrite_family_to_v2(self, directory: Path) -> None:
        manifest = read_document(directory / "run.json")
        manifest["schema_version"] = 2
        (directory / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
        for path in (directory / "steps").glob("*.json"):
            document = read_document(path)
            document["schema_version"] = 2
            for field in (
                "backend_started_at",
                "backend_finished_at",
                "backend_updated_at",
            ):
                document.pop(field, None)
            path.write_text(json.dumps(document), encoding="utf-8")

    def test_v3_run_reopens_with_backend_evidence_and_observation_semantics(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        directory = tmp_path / "state"
        repo = initialize_repo(directory)
        repo.transition("step-a", self._terminal_failure_transition())
        reader = JsonRunStateReader(str(directory))
        step = reader.get_step("step-a")
        assert step.status is InvocationStatus.FAILED
        assert step.failed_at == FIXED_NOW
        assert step.backend_started_at == FIXED_NOW - timedelta(seconds=12)
        assert step.backend_finished_at == FIXED_NOW - timedelta(seconds=3)
        assert step.backend_updated_at == FIXED_NOW - timedelta(seconds=2)
        assert step.duration_seconds == pytest.approx(3.5)
        assert step.timestamp_semantics == "observation"

    def test_v2_run_reopens_with_legacy_mixed_semantics_and_no_backend_evidence(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        directory = tmp_path / "state"
        repo = initialize_repo(directory)
        repo.transition("step-a", self._terminal_failure_transition())
        self._rewrite_family_to_v2(directory)
        reader = JsonRunStateReader(str(directory))
        snapshot = reader.snapshot()
        step = reader.get_step("step-a")
        assert step.status is InvocationStatus.FAILED
        # Historical values are preserved exactly, including the duration.
        assert step.failed_at == FIXED_NOW
        assert step.queued_at == FIXED_NOW
        assert step.duration_seconds == pytest.approx(3.5)
        assert step.backend_id == "backend-7"
        # No backend evidence is inferred from legacy terminal timestamps.
        assert step.backend_started_at is None
        assert step.backend_finished_at is None
        assert step.backend_updated_at is None
        assert step.timestamp_semantics == "legacy_mixed"
        assert snapshot.status is ToolRunStatus.RUNNING  # step-b still queued

    def test_v2_run_refresh_preserves_legacy_semantics(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        directory = tmp_path / "state"
        repo = initialize_repo(directory)
        repo.transition("step-a", self._terminal_failure_transition())
        self._rewrite_family_to_v2(directory)
        reader = JsonRunStateReader(str(directory))
        reader.refresh()
        step = reader.get_step("step-a")
        assert step.timestamp_semantics == "legacy_mixed"
        assert step.backend_finished_at is None

    def test_mixed_version_family_fails_closed(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        """A v3 manifest with a v2 step document (or vice versa) is unreadable."""
        directory = tmp_path / "state"
        repo = initialize_repo(directory)
        repo.transition("step-a", self._terminal_failure_transition())
        manifest = read_document(directory / "run.json")
        manifest["schema_version"] = 2
        (directory / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
        # Step documents stay v3 while the manifest is v2.
        with pytest.raises(RuntimeError, match="does not match the plan's version"):
            JsonRunStateReader(str(directory))

    def test_unsupported_v1_family_still_fails_closed_by_name(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        directory = tmp_path / "state"
        initialize_repo(directory)
        manifest = read_document(directory / "run.json")
        manifest["schema_version"] = 1
        (directory / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(RuntimeError, match="schema version 1"):
            JsonRunStateReader(str(directory))


# One complete version-2 run family, byte-exactly as the version-2 encoder
# persisted it, frozen here as a literal. Unlike the derived fixtures above
# (the current encoder with keys removed or versions rewritten), these literals
# cannot drift with the current codec: they pin what a version-2 package
# actually persisted.
_LITERAL_BASELINE_V2_MANIFEST = """\
{
  "invoker_config": {
    "executable": "empiroar"
  },
  "invoker_type": "subprocess",
  "output_path": "/data/results",
  "provenance": {
    "options": {
      "axes": [
        "sample_set",
        "phenotypes",
        "target_chromosomes"
      ],
      "chroms_per_batch": 3,
      "nested": {
        "count": 3,
        "empty": null,
        "enabled": true,
        "items": [
          1,
          "two",
          false
        ],
        "ratio": 0.5
      },
      "phenotypes_per_batch": 7,
      "sample_sets_per_batch": 2,
      "unicode": "kötőség"
    },
    "strategy": "gwas"
  },
  "run_id": "run-1",
  "schema_version": 2,
  "steps": [
    {
      "command": {
        "argv": [
          "empiroar",
          "gwas",
          "--input=/data/step-a"
        ],
        "env": {
          "EMPIROAR_LOG_LEVEL": "INFO",
          "közös": "érték"
        }
      },
      "step_key": "step-a",
      "tool_config": {
        "flags": [
          1,
          2
        ],
        "input": "/data/step-a",
        "on": true
      }
    }
  ],
  "tool_name": "gwas"
}
"""

_LITERAL_BASELINE_V2_STEP = """\
{
  "backend_id": "backend-7",
  "cancelled_at": null,
  "duration_seconds": 1.25,
  "error": {
    "errno": 28,
    "message": "no space left",
    "type_name": "OSError"
  },
  "exit_code": 3,
  "failed_at": "2026-09-16T20:30:45+00:00",
  "process_id": 1234,
  "queued_at": "2026-09-16T20:30:35+00:00",
  "run_id": "run-1",
  "running_at": "2026-09-16T20:30:37+00:00",
  "schema_version": 2,
  "status": "failed",
  "stderr_location": "/logs/err.log",
  "stdout_location": "/logs/out.log",
  "step_key": "step-a",
  "submitted_at": "2026-09-16T20:30:36+00:00",
  "succeeded_at": null,
  "termination_signal": null,
  "unknown_at": null
}
"""


class TestLiteralBaselineV2Family:
    """The frozen literals decode with legacy semantics;
    documents no current encoder can produce.
    """

    def test_literal_baseline_v2_family_reopens_with_legacy_semantics(
        self, tmp_path: Path
    ) -> None:
        directory = tmp_path / "state"
        (directory / "steps").mkdir(parents=True)
        (directory / "run.json").write_text(
            _LITERAL_BASELINE_V2_MANIFEST, encoding="utf-8"
        )
        (directory / "steps" / "step-a.json").write_text(
            _LITERAL_BASELINE_V2_STEP, encoding="utf-8"
        )
        reader = JsonRunStateReader(str(directory))
        snapshot = reader.snapshot()
        assert snapshot.plan.run_id == "run-1"
        assert snapshot.plan.tool_name == "gwas"
        step = reader.get_step("step-a")
        assert step.status is InvocationStatus.FAILED
        # Historical values are preserved exactly, never migrated.
        assert step.failed_at == FIXED_NOW
        assert step.queued_at == FIXED_NOW - timedelta(seconds=10)
        assert step.submitted_at == FIXED_NOW - timedelta(seconds=9)
        assert step.running_at == FIXED_NOW - timedelta(seconds=8)
        assert step.exit_code == 3
        assert step.duration_seconds == pytest.approx(1.25)
        assert step.error == InvocationError("OSError", "no space left", errno=28)
        # No backend evidence is inferred from legacy terminal timestamps.
        assert step.backend_started_at is None
        assert step.backend_finished_at is None
        assert step.backend_updated_at is None
        assert step.timestamp_semantics == "legacy_mixed"
        # The frozen documents are exactly the version-2 key sets.
        assert set(json.loads(_LITERAL_BASELINE_V2_STEP)) == STEP_DOCUMENT_KEYS_V2
        assert set(json.loads(_LITERAL_BASELINE_V2_MANIFEST)) == MANIFEST_KEYS


class TestStrictPlanDecoding:
    """decode_plan_document fails closed for direct Python mapping callers.

    ``json.loads`` can never produce them, but a direct caller can hand the
    decoder an arbitrary object, a non-string key, a non-finite float, or a
    reference cycle inside a config container; each must be rejected as a
    :class:`RuntimeError` rather than frozen into the owned plan.
    """

    def test_arbitrary_object_in_config_rejected(self, fixed_clock: None) -> None:
        document = encode_plan_document(make_plan())
        document["provenance"]["options"]["sentinel"] = object()
        with pytest.raises(RuntimeError):
            decode_plan_document(document)

    def test_non_string_key_in_config_rejected(self, fixed_clock: None) -> None:
        document = encode_plan_document(make_plan())
        document["steps"][0]["tool_config"]["outer"] = {7: "seven"}
        with pytest.raises(RuntimeError):
            decode_plan_document(document)

    def test_reference_cycle_in_config_rejected(self, fixed_clock: None) -> None:
        document = encode_plan_document(make_plan())
        config = document["invoker_config"]
        config["loop"] = config
        with pytest.raises(RuntimeError) as excinfo:
            decode_plan_document(document)
        # The guard must fail closed itself, not crash the decode recursion.
        assert not isinstance(excinfo.value, RecursionError)

    def test_non_finite_float_in_config_rejected(self, fixed_clock: None) -> None:
        document = encode_plan_document(make_plan())
        document["provenance"]["options"]["ratio"] = float("nan")
        with pytest.raises(RuntimeError):
            decode_plan_document(document)


class TestTimelineCoherence:
    """A step document's status timestamps must form one coherent timeline."""

    @pytest.mark.parametrize(
        "base_status,mutation",
        [
            (
                InvocationStatus.FAILED,
                {"failed_at": None},
            ),  # terminal status without its own timestamp
            (
                InvocationStatus.QUEUED,
                {"submitted_at": FIXED_NOW.isoformat()},
            ),  # queued document carries a later stamp
            (
                InvocationStatus.QUEUED,
                {"queued_at": None},
            ),  # every document must be queued at some point
            (
                InvocationStatus.SUBMITTED,
                {"running_at": FIXED_NOW.isoformat()},
            ),  # submitted document carries a later stamp
            (
                InvocationStatus.RUNNING,
                {"failed_at": FIXED_NOW.isoformat()},
            ),  # running document carries a terminal stamp
            (
                InvocationStatus.FAILED,
                {"submitted_at": None},
            ),  # running/terminal without submitted_at
            (
                InvocationStatus.FAILED,
                {"cancelled_at": FIXED_NOW.isoformat()},
            ),  # two terminal timestamps
            (
                InvocationStatus.FAILED,
                {
                    "running_at": "2026-09-16T20:30:44+00:00",
                    "failed_at": "2026-09-16T20:30:43+00:00",
                },
            ),  # terminal precedes running_at
        ],
        ids=[
            "terminal-without-timestamp",
            "queued-carries-later",
            "queued-without-timestamp",
            "submitted-carries-later",
            "running-carries-terminal",
            "running-without-submitted",
            "two-terminal-timestamps",
            "terminal-before-running",
        ],
    )
    def test_incoherent_timelines_fail_closed(
        self,
        fixed_clock: None,
        base_status: InvocationStatus,
        mutation: dict[str, Any],
    ) -> None:
        document = encode_step_document(_status_snapshot(base_status))
        document.update(mutation)
        with pytest.raises(RuntimeError):
            decode_step_snapshot(document, make_plan())


class TestTerminalEvidenceCoherence:
    def test_corrupt_terminal_evidence_fails_closed(self, fixed_clock: None) -> None:
        # The write-side state contract exercises the full shared status
        # evidence matrix. Keep one corrupt document to pin the read boundary.
        document = encode_step_document(_status_snapshot(InvocationStatus.FAILED))
        document["exit_code"] = 0
        with pytest.raises(
            RuntimeError, match="failed status must not carry exit_code 0"
        ):
            decode_step_snapshot(document, make_plan())


class TestStrictJsonEmission:
    def test_encoding_rejects_nonfinite_values(self) -> None:
        with pytest.raises(ValueError):
            state._json_text({"duration_seconds": float("nan")})
        with pytest.raises(ValueError):
            state._json_text({"ratio": float("inf")})
        with pytest.raises(ValueError):
            state._json_text({"ratio": float("-inf")})

    def test_nonfinite_json_literals_in_documents_fail_closed(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        initialize_repo(tmp_path / "state")
        document = read_document(tmp_path / "state" / "steps" / "step-b.json")
        document["duration_seconds"] = float("nan")
        (tmp_path / "state" / "steps" / "step-b.json").write_text(
            json.dumps(document), encoding="utf-8"
        )
        with pytest.raises(RuntimeError):
            JsonRunStateReader(str(tmp_path / "state"))


class TestStepKeyEncoding:
    def test_plain_keys_are_identity(self) -> None:
        assert encode_step_key("gwas-single") == "gwas-single"
        assert encode_step_key("step-a_b.c~") == "step-a_b.c~"

    def test_separators_and_unicode_are_percent_encoded(self) -> None:
        encoded = encode_step_key("cohort a/x")
        assert encoded == "cohort%20a%2Fx"
        assert decode_step_key(encoded) == "cohort a/x"
        assert decode_step_key(encode_step_key("kötőség")) == "kötőség"

    def test_non_canonical_stems_rejected(self) -> None:
        with pytest.raises(ValueError):
            decode_step_key("gwas single")  # raw space, never written by codecs

    def test_uppercase_letters_are_percent_encoded(self) -> None:
        # Uppercase is encoded so two keys differing only in case still yield
        # distinct filenames on case-insensitive filesystems.
        assert encode_step_key("A") == "%41"
        assert encode_step_key("a") == "a"
        assert encode_step_key("Case") == "%43ase"
        assert encode_step_key("case") == "case"

    def test_case_variant_stems_are_injective_under_case_folding(self) -> None:
        stems = [encode_step_key(key) for key in ("Case", "case", "CASE", "caSe")]
        assert len({stem.casefold() for stem in stems}) == len(stems)
        assert len({stem.lower() for stem in stems}) == len(stems)
        for key in ("Case", "case", "CASE", "caSe"):
            assert decode_step_key(encode_step_key(key)) == key

    def test_repository_persists_case_differing_step_keys(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        plan = make_plan(steps=("Case", "case"))
        JsonRunStateRepository(str(tmp_path / "state")).initialize(plan)
        files = sorted(path.name for path in (tmp_path / "state" / "steps").iterdir())
        assert files == ["%43ase.json", "case.json"]
        reader = JsonRunStateReader(str(tmp_path / "state"))
        assert [step.step_key for step in reader.snapshot().steps] == ["Case", "case"]
        assert reader.get_step("Case").tool_config == {
            "input": "/data/Case",
            "flags": (1, 2),
            "on": True,
        }


# ---------------------------------------------------------------------------
# Repository construction and initialization
# ---------------------------------------------------------------------------


class TestRepositoryLocalization:
    """Local-only state directories and unused-directory initialization."""

    @pytest.mark.parametrize("remote", ["s3://bucket/run", "gs://bucket/run"])
    def test_remote_state_dir_rejected(self, remote: str) -> None:
        with pytest.raises(InvalidConfigurationError):
            JsonRunStateRepository(remote)
        with pytest.raises(InvalidConfigurationError):
            JsonRunStateReader(remote)

    def test_state_dir_normalized_to_absolute_local_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        repo = JsonRunStateRepository("relative/state")
        assert Path(repo.state_dir).is_absolute()
        assert repo.state_dir == str(Path.cwd() / "relative" / "state")

    def test_initialize_rejects_non_empty_state_dir(self, tmp_path: Path) -> None:
        directory = tmp_path / "state"
        directory.mkdir()
        (directory / "stray.txt").write_text("occupied")
        repo = JsonRunStateRepository(str(directory))
        with pytest.raises(ValueError):
            repo.initialize(make_plan())

    def test_initialize_creates_state_directories(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        directory = tmp_path / "fresh"
        initialize_repo(directory)
        assert (directory / "run.json").is_file()
        assert (directory / "steps").is_dir()
        assert (directory / ".tmp").is_dir()
        # The run-scoped repository does not create ``logs/`` (workspaces are
        # owned separately).
        assert not (directory / "logs").exists()

    def test_state_root_symlink_created_after_repository_construction_is_rejected(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        state_root = tmp_path / "state"
        outside = tmp_path / "outside"
        outside.mkdir()
        repo = JsonRunStateRepository(str(state_root))
        os.symlink(outside, state_root, target_is_directory=True)

        with pytest.raises((RuntimeError, OSError, ValueError)):
            repo.initialize(make_plan())

        assert list(outside.iterdir()) == []

    def test_symlinked_parent_component_is_rejected_without_external_writes(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        linked_parent = tmp_path / "linked-parent"
        os.symlink(outside, linked_parent, target_is_directory=True)
        repo = JsonRunStateRepository(str(linked_parent / "state"))

        with pytest.raises((RuntimeError, OSError, ValueError)):
            repo.initialize(make_plan())

        assert list(outside.iterdir()) == []

    def test_run_json_is_not_published_before_step_documents(
        self, tmp_path: Path, fixed_clock: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Step documents are published before ``run.json`` (the initialization
        marker: no partial manifests)."""
        written: list[str] = []
        real = state._atomic_write_json

        def recording(
            destination: Any,
            document: Mapping[str, Any],
            tmp_dir: Any,
            **kwargs: Any,
        ) -> None:
            if destination.name == "run.json":
                steps_dir = destination.parent / "steps"
                for key in ("step-a", "step-b"):
                    assert (steps_dir / f"{key}.json").is_file()
            written.append(destination.name)
            real(destination, document, tmp_dir, **kwargs)

        monkeypatch.setattr(state, "_atomic_write_json", recording)
        initialize_repo(tmp_path / "run-root")
        assert written[-1] == "run.json"
        assert written.count("run.json") == 1
        assert written[:-1] == ["step-a.json", "step-b.json"]

    def test_initialization_durability_order_is_pinned(
        self, tmp_path: Path, fixed_clock: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Initialization durability order: the new root's parent is synced
        first (durably publishing it), then every step replacement, then the
        steps directory sync, then run.json, then the root sync."""
        events: list[tuple[str, str]] = []
        real_write = state._atomic_write_json
        real_sync = state._fsync_descriptor

        def recording_write(
            destination: Any,
            document: Mapping[str, Any],
            tmp_dir: Any,
            **kwargs: Any,
        ) -> None:
            events.append(("replace", destination.name))
            real_write(destination, document, tmp_dir, **kwargs)

        def recording_sync(descriptor: int) -> None:
            identity = os.fstat(descriptor)
            candidates = (directory.parent, directory, directory / "steps")
            label = next(
                str(candidate)
                for candidate in candidates
                if candidate.exists()
                and (os.stat(candidate).st_dev, os.stat(candidate).st_ino)
                == (identity.st_dev, identity.st_ino)
            )
            events.append(("fsync", label))
            real_sync(descriptor)

        monkeypatch.setattr(state, "_atomic_write_json", recording_write)
        monkeypatch.setattr(state, "_fsync_descriptor", recording_sync)
        directory = tmp_path / "ordered"
        initialize_repo(directory)
        assert events == [
            ("fsync", str(directory.parent)),
            ("fsync", str(directory)),
            ("replace", "step-a.json"),
            ("replace", "step-b.json"),
            ("fsync", str(directory / "steps")),
            ("replace", "run.json"),
            ("fsync", str(directory)),
        ]

    def test_initialization_failure_leaves_invalid_plan_untouched(
        self, tmp_path: Path
    ) -> None:
        directory = tmp_path / "invalid-plan"
        repo = JsonRunStateRepository(str(directory))
        plan = make_plan(steps=("dup", "dup"))
        with pytest.raises(ValueError):
            repo.initialize(plan)
        assert not directory.exists()

    def test_run_json_is_byte_deterministic(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        first = tmp_path / "first"
        second = tmp_path / "second"
        initialize_repo(first)
        initialize_repo(second)
        manifest_first = (first / "run.json").read_bytes()
        manifest_second = (second / "run.json").read_bytes()
        assert manifest_first == manifest_second
        for key in ("step-a", "step-b"):
            assert (first / "steps" / f"{key}.json").read_bytes() == (
                second / "steps" / f"{key}.json"
            ).read_bytes()


class TestRootCreationDurability:
    """A newly created state root is durably published before documents land."""

    def test_initialization_syncs_parent_of_every_created_directory(
        self, tmp_path: Path, fixed_clock: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []
        real_sync = state._fsync_descriptor

        root = tmp_path / "deep" / "chain" / "state"

        def recording_sync(descriptor: int) -> None:
            identity = os.fstat(descriptor)
            candidates = (
                tmp_path,
                tmp_path / "deep",
                tmp_path / "deep" / "chain",
                root,
                root / "steps",
            )
            label = next(
                str(candidate)
                for candidate in candidates
                if candidate.exists()
                and (os.stat(candidate).st_dev, os.stat(candidate).st_ino)
                == (identity.st_dev, identity.st_ino)
            )
            events.append(label)
            real_sync(descriptor)

        monkeypatch.setattr(state, "_fsync_descriptor", recording_sync)
        initialize_repo(root)
        # Deepest created directory's parent first, then each created
        # ancestor's parent, so the entire chain is crash-durable.
        assert events == [
            str(tmp_path),
            str(tmp_path / "deep"),
            str(tmp_path / "deep" / "chain"),
            str(root),
            str(root / "steps"),
            str(root),
        ]

    def test_existing_root_requires_no_parent_publication(
        self, tmp_path: Path, fixed_clock: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        directory = tmp_path / "existing"
        directory.mkdir()
        events: list[str] = []
        real_sync = state._fsync_descriptor

        def recording_sync(descriptor: int) -> None:
            identity = os.fstat(descriptor)
            for candidate in (directory, directory / "steps"):
                if candidate.exists() and (
                    os.stat(candidate).st_dev,
                    os.stat(candidate).st_ino,
                ) == (identity.st_dev, identity.st_ino):
                    events.append(str(candidate))
                    break
            real_sync(descriptor)

        monkeypatch.setattr(state, "_fsync_descriptor", recording_sync)
        initialize_repo(directory)
        # Only the in-root publication syncs run; the pre-existing parent is
        # already durable and is left alone.
        assert events == [str(directory), str(directory / "steps"), str(directory)]

    def test_parent_publication_failure_is_potentially_committed(
        self, tmp_path: Path, fixed_clock: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        directory = tmp_path / "child" / "state"
        real_sync = state._fsync_descriptor

        def conditional(descriptor: int) -> None:
            identity = os.fstat(descriptor)
            tmp_identity = os.stat(tmp_path)
            if (identity.st_dev, identity.st_ino) == (
                tmp_identity.st_dev,
                tmp_identity.st_ino,
            ):
                raise OSError(errno.EIO, "injected parent sync failure")
            real_sync(descriptor)

        monkeypatch.setattr(state, "_fsync_descriptor", conditional)
        repo = JsonRunStateRepository(str(directory))
        with pytest.raises(OSError) as excinfo:
            repo.initialize(make_plan())
        assert "potentially committed" in str(excinfo.value)
        # Durability publication happens before any document write: the
        # repository stopped at the commit point and refuses further work.
        assert not (directory / "run.json").exists()
        assert not (directory / "steps").exists()
        with pytest.raises(RuntimeError):
            repo.initialize(make_plan())
        with pytest.raises(RuntimeError):
            repo.transition("step-a", make_transition(InvocationStatus.FAILED))


# ---------------------------------------------------------------------------
# Concurrent sibling roots below one initially missing parent
# ---------------------------------------------------------------------------


class TestConcurrentSiblingInitialization:
    def test_loser_of_shared_parent_mkdir_reopens_without_ownership(
        self, tmp_path: Path, fixed_clock: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Two sibling state roots under one new parent initialize together.

        Both initializers walk the same absent parent component and race its
        ``os.mkdir``; exactly one raises FileExistsError. The loser must
        reopen and validate the component through the existing no-follow
        descriptor open instead of failing the initialization, and must not
        claim the shared parent as its own creation.
        """
        parent = tmp_path / "shared-parent"
        siblings = (parent / "sibling-a", parent / "sibling-b")

        # Both threads are gathered at the shared parent's mkdir before
        # either may proceed, so the lost-mkdir race is deterministic rather
        # than scheduling-dependent.
        mkdir_barrier = threading.Barrier(len(siblings))
        real_mkdir = os.mkdir

        def raced_mkdir(path: str, *args: Any, **kwargs: Any) -> None:
            if kwargs.get("dir_fd") is not None and path == parent.name:
                mkdir_barrier.wait(timeout=10)
            real_mkdir(path, *args, **kwargs)

        monkeypatch.setattr(os, "mkdir", raced_mkdir)

        created_per_chain: list[list[str]] = []
        real_open_chain = state._open_directory_chain

        def recording_open_chain(path: str, **kwargs: Any) -> tuple[int, list[str]]:
            descriptor, created = real_open_chain(path, **kwargs)
            created_per_chain.append(created)
            return descriptor, created

        monkeypatch.setattr(state, "_open_directory_chain", recording_open_chain)

        errors: list[BaseException] = []
        repositories: dict[str, JsonRunStateRepository] = {}

        def initializer(target: Path) -> None:
            try:
                repository = JsonRunStateRepository(str(target))
                repository.initialize(make_plan())
                repositories[repository.state_dir] = repository
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [
            threading.Thread(target=initializer, args=(sibling,))
            for sibling in siblings
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
            assert not thread.is_alive(), "sibling initialization deadlocked"
        assert errors == [], "concurrent sibling initialization failed"

        # Each sibling is a fully initialized, readable state root.
        for sibling in siblings:
            repository = repositories[os.path.abspath(str(sibling))]
            assert (sibling / "run.json").is_file()
            assert (sibling / "steps" / "step-a.json").is_file()
            assert (sibling / "steps" / "step-b.json").is_file()
            assert repository.snapshot().plan.run_id == "run-1"
            assert repository.get_step("step-a").status is InvocationStatus.QUEUED

        # Exactly one initializer created the shared parent; the loser of the
        # mkdir reopened the component and claimed only its own sibling root.
        parent_path = os.path.abspath(str(parent))
        parent_creators = [
            created
            for created in created_per_chain
            if parent_path in (os.path.abspath(item) for item in created)
        ]
        assert len(created_per_chain) == len(siblings)
        assert len(parent_creators) == 1
        deepest = {os.path.abspath(created[-1]) for created in created_per_chain}
        assert deepest == {os.path.abspath(str(sibling)) for sibling in siblings}


# ---------------------------------------------------------------------------
# Transitions: ordering, atomicity, and sync failures
# ---------------------------------------------------------------------------


class TestTransitionPersistence:
    """Atomic replacement with ordinary pre-replace failures versus
    "potentially committed" post-replace directory-sync failures."""

    def test_transition_replaces_step_document(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        repo = initialize_repo(tmp_path / "state")
        repo.transition("step-a", make_transition(InvocationStatus.FAILED, exit_code=3))
        document = read_document(tmp_path / "state" / "steps" / "step-a.json")
        assert document["status"] == "failed"
        assert document["exit_code"] == 3
        assert document["failed_at"] == FIXED_NOW.isoformat()

    def test_idempotent_repeat_does_not_rewrite_document(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        repo = initialize_repo(tmp_path / "state")
        transition = make_transition(InvocationStatus.FAILED, exit_code=3)
        repo.transition("step-a", transition)
        before = (tmp_path / "state" / "steps" / "step-a.json").read_bytes()
        repo.transition("step-a", transition)
        assert (tmp_path / "state" / "steps" / "step-a.json").read_bytes() == before

    def test_pre_replace_failure_is_an_ordinary_oserror(
        self, tmp_path: Path, fixed_clock: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = initialize_repo(tmp_path / "state")
        before = (tmp_path / "state" / "steps" / "step-a.json").read_bytes()
        real_write = state._atomic_write_json
        exploded = False

        def conditional(
            destination: Any,
            document: Mapping[str, Any],
            tmp_dir: Any,
            **kwargs: Any,
        ) -> None:
            if exploded:
                raise OSError(errno.EROFS, "read-only filesystem")
            real_write(destination, document, tmp_dir, **kwargs)

        # The real writer stays in place throughout; the fault is armed and
        # then disarmed through the flag rather than by un-monkeypatching.
        monkeypatch.setattr(state, "_atomic_write_json", conditional)
        exploded = True
        with pytest.raises(OSError) as excinfo:
            repo.transition(
                "step-a", make_transition(InvocationStatus.FAILED, exit_code=3)
            )
        assert "potentially committed" not in str(excinfo.value)
        assert excinfo.value.errno == errno.EROFS
        # Nothing was replaced and the repository is still usable.
        assert (tmp_path / "state" / "steps" / "step-a.json").read_bytes() == before
        exploded = False
        repo.transition(
            "step-a", make_transition(InvocationStatus.FAILED, FIXED_NOW, exit_code=3)
        )
        document = read_document(tmp_path / "state" / "steps" / "step-a.json")
        assert document["status"] == "failed"

    def test_pre_replace_failure_on_a_normalized_transition_then_retry_applies(
        self, tmp_path: Path, fixed_clock: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A pre-replace failure on a normalized transition advances no replay
        history: the identical retry is applied and normalized again.
        """
        repo = initialize_repo(tmp_path / "state")
        repo.transition(
            "step-a", make_transition(InvocationStatus.SUBMITTED, FIXED_NOW)
        )
        repo.transition(
            "step-a",
            make_transition(InvocationStatus.RUNNING, FIXED_NOW + timedelta(seconds=1)),
        )
        step_document = tmp_path / "state" / "steps" / "step-a.json"
        before = step_document.read_bytes()
        real_write = state._atomic_write_json
        exploded = False

        def conditional(
            destination: Any,
            document: Mapping[str, Any],
            tmp_dir: Any,
            **kwargs: Any,
        ) -> None:
            if exploded:
                raise OSError(errno.EROFS, "read-only filesystem")
            real_write(destination, document, tmp_dir, **kwargs)

        monkeypatch.setattr(state, "_atomic_write_json", conditional)
        # Backward proposal: the effective transition is normalized onto the
        # running observation, but the write refuses before any replace.
        raw = make_transition(
            InvocationStatus.FAILED, FIXED_NOW - timedelta(seconds=30), exit_code=3
        )
        exploded = True
        with pytest.raises(OSError) as excinfo:
            repo.transition("step-a", raw)
        assert "potentially committed" not in str(excinfo.value)
        assert step_document.read_bytes() == before
        exploded = False
        # The failed write advanced neither the repository's applied mirror
        # nor anything else: the identical retry is applied, not a no-op.
        outcome = repo.transition("step-a", raw)
        assert outcome is not None
        assert outcome.effective_timestamp == FIXED_NOW + timedelta(seconds=1)
        document = read_document(step_document)
        assert document["status"] == "failed"
        assert document["failed_at"] == (FIXED_NOW + timedelta(seconds=1)).isoformat()
        # Once the transition is durably applied, the same raw transition is the
        # idempotent exact replay: no metadata, no rewrite.
        settled = step_document.read_bytes()
        assert repo.transition("step-a", raw) is None
        assert step_document.read_bytes() == settled

    def test_replacement_is_visible_when_directory_sync_runs(
        self, tmp_path: Path, fixed_clock: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = initialize_repo(tmp_path / "state")
        observed: list[str] = []
        real_sync = state._fsync_descriptor

        def recording_sync(descriptor: int) -> None:
            document = read_document(tmp_path / "state" / "steps" / "step-a.json")
            observed.append(document["status"])
            real_sync(descriptor)

        monkeypatch.setattr(state, "_fsync_descriptor", recording_sync)
        repo.transition("step-a", make_transition(InvocationStatus.FAILED, exit_code=3))
        # By the time the directory sync runs, the atomic replacement has
        # landed: the sync observes the new document, never a partial write.
        assert observed[-1] == "failed"

    def test_post_replace_sync_failure_is_potentially_committed(
        self, tmp_path: Path, fixed_clock: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = initialize_repo(tmp_path / "state")

        def explode(descriptor: int) -> None:
            raise OSError(errno.EIO, "directory sync failed")

        monkeypatch.setattr(state, "_fsync_descriptor", explode)
        with pytest.raises(OSError) as excinfo:
            repo.transition(
                "step-a", make_transition(InvocationStatus.FAILED, exit_code=3)
            )
        message = str(excinfo.value)
        assert "potentially committed" in message
        # The replacement itself landed; only the sync failed.
        document = read_document(tmp_path / "state" / "steps" / "step-a.json")
        assert document["status"] == "failed"
        # The repository refuses further writes rather than silently retrying
        # the transition with changed evidence.
        with pytest.raises(RuntimeError):
            repo.transition(
                "step-a",
                make_transition(
                    InvocationStatus.FAILED,
                    FIXED_NOW + timedelta(seconds=1),
                    exit_code=7,
                ),
            )
        with pytest.raises(RuntimeError):
            repo.transition("step-b", make_transition(InvocationStatus.CANCELLED))

    def test_directory_sync_invoked_for_steps_and_root(
        self, tmp_path: Path, fixed_clock: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = tmp_path / "state"
        steps = root / "steps"
        synced_descriptors: list[tuple[int, int]] = []
        real_fd_sync = state._fsync_descriptor

        def recording_fd_sync(descriptor: int) -> None:
            stat = os.fstat(descriptor)
            synced_descriptors.append((stat.st_dev, stat.st_ino))
            real_fd_sync(descriptor)

        def identifies(directory: Path) -> bool:
            stat = os.stat(directory)
            return any(
                identity == (stat.st_dev, stat.st_ino)
                for identity in synced_descriptors
            )

        monkeypatch.setattr(state, "_fsync_descriptor", recording_fd_sync)
        repo = initialize_repo(root)
        assert identifies(steps)
        assert identifies(root)
        repo.transition(
            "step-a",
            make_transition(InvocationStatus.SUBMITTED, backend_id="b", process_id=1),
        )
        # Transitions anchor the rename to the steps directory descriptor and
        # sync that same descriptor, so the swapped-symlink window is closed.
        assert identifies(steps)


# ---------------------------------------------------------------------------
# Readers, corruption, and active inspection
# ---------------------------------------------------------------------------


class TestDirectorySyncDurability:
    """The sync helper suppresses only recognized unsupported cases."""

    @pytest.fixture()
    def sync_target(self, tmp_path: Path) -> Path:
        directory = tmp_path / "sync-target"
        directory.mkdir()
        return directory

    def _arm_os(
        self,
        monkeypatch: pytest.MonkeyPatch,
        directory: Path,
        open_errno: int | None = None,
        fsync_errno: int | None = None,
    ) -> None:
        real_open = os.open
        real_fsync = os.fsync

        def fake_open(path: Any, flags: int) -> int:
            if Path(path) == directory and open_errno is not None:
                raise OSError(open_errno, "injected open failure")
            return real_open(path, flags)

        def fake_fsync(descriptor: int) -> None:
            if fsync_errno is not None:
                raise OSError(fsync_errno, "injected fsync failure")
            real_fsync(descriptor)

        monkeypatch.setattr(os, "open", fake_open)
        monkeypatch.setattr(os, "fsync", fake_fsync)

    def test_unsupported_open_is_suppressed(
        self, sync_target: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._arm_os(monkeypatch, sync_target, open_errno=errno.EINVAL)
        state._fsync_directory(UPath(str(sync_target)))

    def test_unsupported_fsync_is_suppressed(
        self, sync_target: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._arm_os(monkeypatch, sync_target, fsync_errno=errno.EINVAL)
        state._fsync_directory(UPath(str(sync_target)))

    def test_operational_open_failure_propagates(
        self, sync_target: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._arm_os(monkeypatch, sync_target, open_errno=errno.EMFILE)
        with pytest.raises(OSError):
            state._fsync_directory(UPath(str(sync_target)))

    def test_operational_fsync_failure_propagates(
        self, sync_target: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._arm_os(monkeypatch, sync_target, fsync_errno=errno.EIO)
        with pytest.raises(OSError):
            state._fsync_directory(UPath(str(sync_target)))

    def test_unsupported_sync_is_silently_accepted_during_transition(
        self, tmp_path: Path, fixed_clock: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = initialize_repo(tmp_path / "state")
        monkeypatch.setattr(state, "_fsync_descriptor", lambda descriptor: None)
        repo.transition("step-a", make_transition(InvocationStatus.FAILED, exit_code=3))
        document = read_document(tmp_path / "state" / "steps" / "step-a.json")
        assert document["status"] == "failed"


class TestReaderValidation:
    """Reader refresh seeing only complete old or complete new state, and
    malformed/missing/extra/mismatched/duplicate state failing closed."""

    def test_reader_requires_published_run_json(self, tmp_path: Path) -> None:
        with pytest.raises(RuntimeError):
            JsonRunStateReader(str(tmp_path / "nothing"))

    def test_fresh_reader_inspects_active_repository(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        repo = initialize_repo(tmp_path / "state")
        reader = JsonRunStateReader(str(tmp_path / "state"))
        snapshot = reader.snapshot()
        assert snapshot.status is ToolRunStatus.QUEUED
        repo.transition(
            "step-a",
            make_transition(InvocationStatus.SUBMITTED, backend_id="b1", process_id=1),
        )
        assert reader.get_step("step-a").status is InvocationStatus.QUEUED
        reader.refresh()
        assert reader.get_step("step-a").status is InvocationStatus.SUBMITTED
        assert reader.get_step("step-a").backend_id == "b1"
        # A second reader opened mid-run observes the terminal step too.
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.RUNNING,
                FIXED_NOW + timedelta(seconds=1),
                backend_id="b1",
                process_id=1,
            ),
        )
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.SUCCEEDED,
                FIXED_NOW + timedelta(seconds=2),
                exit_code=0,
            ),
        )
        reopened = JsonRunStateReader(str(tmp_path / "state"))
        assert reopened.get_step("step-a").status is InvocationStatus.SUCCEEDED

    def test_reserved_tmp_contents_are_ignored(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        """Reserved ``.tmp`` contents that readers never interpret as state."""
        initialize_repo(tmp_path / "state")
        (tmp_path / "state" / ".tmp" / "half-written.json").write_text("{not json")
        reader = JsonRunStateReader(str(tmp_path / "state"))
        reader.refresh()
        assert reader.snapshot().status is ToolRunStatus.QUEUED

    @pytest.mark.parametrize(
        "damage",
        [
            "delete-step",
            "corrupt-step",
            "extra-step-file",
            "extra-non-json-file",
            "extra-subdirectory",
            "mismatched-step-key",
            "mismatched-run-id",
            "corrupt-run-extra-field",
        ],
        ids=[
            "delete",
            "malformed",
            "extra",
            "extra-non-json",
            "extra-subdir",
            "mismatched-key",
            "mismatched-run",
            "extra-field",
        ],
    )
    def test_corrupt_state_fails_closed(
        self, tmp_path: Path, fixed_clock: None, damage: str
    ) -> None:
        initialize_repo(tmp_path / "state")
        steps_dir = tmp_path / "state" / "steps"
        if damage == "delete-step":
            (steps_dir / "step-b.json").unlink()
        elif damage == "corrupt-step":
            (steps_dir / "step-b.json").write_text("{corrupt", encoding="utf-8")
        elif damage == "extra-step-file":
            # A fully valid document that names a step absent from the plan;
            # only the unexpected-entry rule can reject it.
            document = read_document(steps_dir / "step-a.json")
            document["step_key"] = "unplanned"
            (steps_dir / "unplanned.json").write_text(
                json.dumps(document), encoding="utf-8"
            )
        elif damage == "extra-non-json-file":
            (steps_dir / "stray.txt").write_text("not a step document")
        elif damage == "extra-subdirectory":
            (steps_dir / "nested").mkdir()
        elif damage == "mismatched-step-key":
            document = read_document(steps_dir / "step-a.json")
            document["step_key"] = "step-b"
            (steps_dir / "step-a.json").write_text(
                json.dumps(document), encoding="utf-8"
            )
        elif damage == "mismatched-run-id":
            document = read_document(steps_dir / "step-a.json")
            document["run_id"] = "other-run"
            (steps_dir / "step-a.json").write_text(
                json.dumps(document), encoding="utf-8"
            )
        elif damage == "corrupt-run-extra-field":
            document = read_document(tmp_path / "state" / "run.json")
            document["surprise"] = 1
            (tmp_path / "state" / "run.json").write_text(
                json.dumps(document), encoding="utf-8"
            )
        with pytest.raises(RuntimeError):
            JsonRunStateReader(str(tmp_path / "state"))

    def test_duplicate_step_entries_in_manifest_fail_closed(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        initialize_repo(tmp_path / "state")
        document = read_document(tmp_path / "state" / "run.json")
        document["steps"].append(dict(document["steps"][0]))
        (tmp_path / "state" / "run.json").write_text(
            json.dumps(document), encoding="utf-8"
        )
        with pytest.raises(RuntimeError):
            JsonRunStateReader(str(tmp_path / "state"))

    def test_failed_refresh_keeps_previous_complete_snapshot(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        initialize_repo(tmp_path / "state")
        reader = JsonRunStateReader(str(tmp_path / "state"))
        (tmp_path / "state" / "steps" / "step-b.json").write_text(
            "{half-written", encoding="utf-8"
        )
        with pytest.raises(RuntimeError):
            reader.refresh()
        # The reader still serves the last complete, coherent snapshot.
        assert reader.snapshot().status is ToolRunStatus.QUEUED
        assert reader.get_step("step-b").status is InvocationStatus.QUEUED
        # Repairing the document restores refresh. The repaired queued
        # snapshot is derived from the actual on-disk manifest, so it cannot
        # drift from the plan the reader will validate it against.
        with (tmp_path / "state" / "steps" / "step-b.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(
                encode_step_document(
                    _queued_snapshot_from_disk(tmp_path / "state", "step-b")
                ),
                handle,
            )
        reader.refresh()
        assert reader.get_step("step-b").status is InvocationStatus.QUEUED

    @pytest.mark.parametrize("surface", ["reader", "repository"])
    def test_refresh_rejects_a_changed_but_valid_manifest(
        self, tmp_path: Path, fixed_clock: None, surface: str
    ) -> None:
        repo = initialize_repo(tmp_path / "state")
        refreshable: Any = (
            JsonRunStateReader(str(tmp_path / "state")) if surface == "reader" else repo
        )
        before = refreshable.snapshot()
        manifest_path = tmp_path / "state" / "run.json"
        manifest = read_document(manifest_path)
        manifest["invoker_config"] = {"executable": "different-but-valid"}
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        with pytest.raises(RuntimeError, match="plan"):
            refreshable.refresh()

        assert refreshable.snapshot() == before

    def test_refresh_does_not_mix_manifest_and_steps_across_root_replacement(
        self, tmp_path: Path, fixed_clock: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        original = tmp_path / "state"
        replacement = tmp_path / "replacement"
        initialize_repo(original)
        replacement_repo = initialize_repo(replacement)
        replacement_repo.transition(
            "step-a", make_transition(InvocationStatus.FAILED, exit_code=7)
        )
        reader = JsonRunStateReader(str(original))
        real_read = state._read_document_no_follow
        swapped = False

        def swap_after_manifest(directory_fd: int, name: str, path: UPath) -> Any:
            nonlocal swapped
            document = real_read(directory_fd, name, path)
            if name == "run.json" and not swapped:
                swapped = True
                original.rename(tmp_path / "original-moved")
                replacement.rename(original)
            return document

        monkeypatch.setattr(state, "_read_document_no_follow", swap_after_manifest)
        reader.refresh()

        assert swapped
        assert reader.get_step("step-a").status is InvocationStatus.QUEUED

    @pytest.mark.parametrize(
        "field,replacement", [("backend_id", "b2"), ("process_id", 2)]
    )
    def test_refresh_rejects_changed_recorded_invocation_identity(
        self,
        tmp_path: Path,
        fixed_clock: None,
        field: str,
        replacement: object,
    ) -> None:
        repo = initialize_repo(tmp_path / "state")
        repo.transition(
            "step-a",
            make_transition(InvocationStatus.SUBMITTED, backend_id="b1", process_id=1),
        )
        reader = JsonRunStateReader(str(tmp_path / "state"))
        before = reader.snapshot()
        document_path = tmp_path / "state" / "steps" / "step-a.json"
        document = read_document(document_path)
        document[field] = replacement
        document_path.write_text(json.dumps(document), encoding="utf-8")

        with pytest.raises(RuntimeError, match=field):
            reader.refresh()

        assert reader.snapshot() == before


def _queued_snapshot_from_disk(root: Path, step_key: str) -> StepSnapshot:
    """Build the queued snapshot one planned step would have at initialization.

    The plan is decoded from the state root's own run.json (not a fresh
    fixture plan), so a repair written through this helper always matches
    the manifest the reader validates step documents against.
    """
    plan = decode_plan_document(read_document(root / "run.json"))
    for planned in plan.steps:
        if planned.step_key == step_key:
            return StepSnapshot(
                run_id=plan.run_id,
                step_key=step_key,
                tool_name=plan.tool_name,
                status=InvocationStatus.QUEUED,
                tool_config=planned.tool_config,
                command=planned.command,
                output_path=plan.output_path,
                queued_at=FIXED_NOW,
            )
    raise AssertionError(f"manifest names no planned step {step_key!r}")


class TestSymlinkContainment:
    """Symlinked state entries are rejected, never read or written through."""

    def test_reader_rejects_symlinked_run_manifest(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        initialize_repo(tmp_path / "state")
        manifest = tmp_path / "state" / "run.json"
        external = tmp_path / "external-run.json"
        external.write_bytes(manifest.read_bytes())
        manifest.unlink()
        os.symlink(external, manifest)
        with pytest.raises(RuntimeError):
            JsonRunStateReader(str(tmp_path / "state"))

    def test_reader_rejects_symlinked_step_document(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        initialize_repo(tmp_path / "state")
        document = tmp_path / "state" / "steps" / "step-a.json"
        external = tmp_path / "external-step.json"
        external.write_bytes(document.read_bytes())
        document.unlink()
        os.symlink(external, document)
        with pytest.raises(RuntimeError):
            JsonRunStateReader(str(tmp_path / "state"))

    def test_reader_rejects_symlinked_steps_directory(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        initialize_repo(tmp_path / "state")
        steps = tmp_path / "state" / "steps"
        steps.rename(tmp_path / "state" / "steps-moved")
        os.symlink(tmp_path, steps)
        with pytest.raises(RuntimeError):
            JsonRunStateReader(str(tmp_path / "state"))

    def test_active_writer_rejects_steps_directory_swap(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        repo = initialize_repo(tmp_path / "state")
        outside = tmp_path / "outside"
        outside.mkdir()
        steps = tmp_path / "state" / "steps"
        steps.rename(tmp_path / "state" / "steps-moved")
        os.symlink(outside, steps)
        with pytest.raises(RuntimeError):
            repo.transition(
                "step-a", make_transition(InvocationStatus.FAILED, exit_code=3)
            )
        # Nothing escaped into the rendezvous target; the real steps
        # directory still holds the untouched queued document.
        assert list(outside.iterdir()) == []
        document = read_document(tmp_path / "state" / "steps-moved" / "step-a.json")
        assert document["status"] == "queued"

    def test_active_writer_rejects_tmp_directory_symlink_swap_without_external_write(
        self,
        tmp_path: Path,
        fixed_clock: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        repo = initialize_repo(tmp_path / "state")
        tmp_directory = tmp_path / "state" / ".tmp"
        tmp_directory.rename(tmp_path / "state" / ".tmp-moved")
        outside = tmp_path / "outside"
        outside.mkdir()
        marker = outside / "marker"
        marker.write_text("unchanged", encoding="utf-8")
        os.symlink(outside, tmp_directory, target_is_directory=True)
        observed_external_entries: list[set[str]] = []
        real_json_text = state._json_text

        def observe_external_write(document: Mapping[str, Any]) -> str:
            observed_external_entries.append(
                {entry.name for entry in outside.iterdir()}
            )
            return real_json_text(document)

        monkeypatch.setattr(state, "_json_text", observe_external_write)
        with pytest.raises(RuntimeError):
            repo.transition(
                "step-a", make_transition(InvocationStatus.FAILED, exit_code=3)
            )

        assert observed_external_entries == []
        assert {entry.name for entry in outside.iterdir()} == {"marker"}
        assert marker.read_text(encoding="utf-8") == "unchanged"

    def test_writer_replaces_symlinked_step_document_without_following(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        repo = initialize_repo(tmp_path / "state")
        document = tmp_path / "state" / "steps" / "step-a.json"
        external = tmp_path / "external-step.json"
        external.write_bytes(document.read_bytes())
        document.unlink()
        os.symlink(external, document)
        # The rename replaces the link itself; the external target is never
        # written through.
        repo.transition("step-a", make_transition(InvocationStatus.FAILED, exit_code=3))
        assert not document.is_symlink()
        assert read_document(document)["status"] == "failed"
        assert json.loads(external.read_text(encoding="utf-8"))["status"] == "queued"

    def test_repository_rejects_symlink_state_dir_component(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        real = tmp_path / "real-state"
        link = tmp_path / "state-link"
        os.symlink(real, link, target_is_directory=True)
        repo = JsonRunStateRepository(str(link))
        with pytest.raises((RuntimeError, OSError, ValueError)):
            repo.initialize(make_plan())
        assert not real.exists()


class TestRepositoryLifecycle:
    def test_repository_refresh_reloads_committed_state(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        repo = initialize_repo(tmp_path / "state")
        repo.transition("step-a", make_transition(InvocationStatus.FAILED, exit_code=2))
        repo.refresh()
        assert repo.snapshot().steps[0].status is InvocationStatus.FAILED

    def test_reader_snapshot_is_immutable_value(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        initialize_repo(tmp_path / "state")
        reader = JsonRunStateReader(str(tmp_path / "state"))
        snapshot = reader.snapshot()
        with pytest.raises(TypeError):
            snapshot.plan.provenance["x"] = 1  # type: ignore[index]
        with pytest.raises(AttributeError):
            snapshot.status = ToolRunStatus.FAILED  # type: ignore[misc]


# ---------------------------------------------------------------------------
# JSON run-state backend: root layout, reservation, lookup, and failures
# ---------------------------------------------------------------------------


def make_run_id(index: int = 0) -> str:
    """One deterministic, strictly valid 32-lowercase-hex run identity."""
    return f"{index:032x}"


class TestJsonRunStateBackendLayout:
    """Root-relative layout, one-time normalization, and cross-instance reads."""

    def test_state_is_stored_under_root_run_id_without_logs(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        root = tmp_path / "root"
        run_id = make_run_id(0)
        backend = JsonRunStateBackend(str(root))
        repository = backend.initialize(make_plan(run_id=run_id))
        run_directory = root / run_id
        assert repository.state_dir == str(run_directory)
        assert (run_directory / "run.json").is_file()
        assert (run_directory / "steps").is_dir()
        assert (run_directory / ".tmp").is_dir()
        assert not (run_directory / "logs").exists()
        assert sorted(entry.name for entry in run_directory.iterdir()) == [
            ".tmp",
            "run.json",
            "steps",
        ]

    def test_root_is_normalized_once_at_construction(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        backend = JsonRunStateBackend("relative/backend-root")
        assert Path(backend.state_dir).is_absolute()
        assert backend.state_dir == str(Path.cwd() / "relative" / "backend-root")

    @pytest.mark.parametrize("remote", ["s3://bucket/runs", "gs://bucket/runs"])
    def test_remote_root_is_rejected_at_construction(self, remote: str) -> None:
        with pytest.raises(InvalidConfigurationError):
            JsonRunStateBackend(remote)

    def test_backend_is_frozen(self, tmp_path: Path) -> None:
        backend = JsonRunStateBackend(str(tmp_path / "root"))
        with pytest.raises(FrozenInstanceError):
            backend.state_dir = "/elsewhere"  # type: ignore[misc]

    def test_get_reader_reopens_run_through_a_new_backend_instance(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        root = tmp_path / "root"
        run_id = make_run_id(0)
        first = JsonRunStateBackend(str(root))
        repository = first.initialize(make_plan(run_id=run_id))
        repository.transition(
            "step-a", make_transition(InvocationStatus.FAILED, exit_code=3)
        )
        second = JsonRunStateBackend(str(root))
        reader = second.get_reader(run_id)
        assert reader.snapshot().plan.run_id == run_id
        assert reader.get_step("step-a").status is InvocationStatus.FAILED
        assert not hasattr(reader, "initialize")
        assert not hasattr(reader, "transition")


class TestJsonRunStateBackendReservation:
    """Reservation never deletes or reuses prior state and preserves residue."""

    def test_existing_empty_run_directory_is_never_reused(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        run_id = make_run_id(0)
        run_directory = root / run_id
        run_directory.mkdir(parents=True)
        backend = JsonRunStateBackend(str(root))
        with pytest.raises(FileExistsError):
            backend.initialize(make_plan(run_id=run_id))
        assert run_directory.is_dir()
        assert list(run_directory.iterdir()) == []
        assert not (run_directory / "run.json").exists()

    def test_partial_run_directory_is_never_reused(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        root = tmp_path / "root"
        run_id = make_run_id(0)
        run_directory = root / run_id
        (run_directory / "steps").mkdir(parents=True)
        backend = JsonRunStateBackend(str(root))
        with pytest.raises(FileExistsError):
            backend.initialize(make_plan(run_id=run_id))
        assert (run_directory / "steps").is_dir()
        assert list((run_directory / "steps").iterdir()) == []
        assert not (run_directory / "run.json").exists()
        assert not (run_directory / ".tmp").exists()

    def test_published_run_directory_is_never_deleted_or_mutated(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        root = tmp_path / "root"
        run_id = make_run_id(0)
        run_directory = root / run_id
        backend = JsonRunStateBackend(str(root))
        repository = backend.initialize(make_plan(run_id=run_id))
        repository.transition(
            "step-a", make_transition(InvocationStatus.FAILED, exit_code=3)
        )
        manifest_before = (run_directory / "run.json").read_bytes()
        step_before = (run_directory / "steps" / "step-a.json").read_bytes()
        with pytest.raises(FileExistsError):
            backend.initialize(make_plan(run_id=run_id))
        assert (run_directory / "run.json").read_bytes() == manifest_before
        assert (run_directory / "steps" / "step-a.json").read_bytes() == step_before
        # The published run stays readable through the original backend.
        reader = backend.get_reader(run_id)
        assert reader.get_step("step-a").status is InvocationStatus.FAILED

    def test_non_directory_run_path_is_a_collision(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        run_id = make_run_id(0)
        root.mkdir()
        (root / run_id).write_text("occupied", encoding="utf-8")
        backend = JsonRunStateBackend(str(root))
        with pytest.raises(FileExistsError):
            backend.initialize(make_plan(run_id=run_id))
        assert (root / run_id).read_text(encoding="utf-8") == "occupied"

    def test_symlinked_run_directory_is_not_overwritten(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        root.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "sentinel").write_text("keep", encoding="utf-8")
        os.symlink(outside, root / make_run_id(0), target_is_directory=True)
        backend = JsonRunStateBackend(str(root))
        with pytest.raises(FileExistsError):
            backend.initialize(make_plan(run_id=make_run_id(0)))
        assert (outside / "sentinel").read_text(encoding="utf-8") == "keep"
        assert {entry.name for entry in outside.iterdir()} == {"sentinel"}

    def test_plan_validation_failure_preserves_the_reserved_directory(
        self, tmp_path: Path
    ) -> None:
        """Reservation precedes repository validation; a rejected plan leaves
        the reserved (empty) directory behind rather than cleaning it up."""
        root = tmp_path / "root"
        run_id = make_run_id(0)
        backend = JsonRunStateBackend(str(root))
        with pytest.raises(ValueError):
            backend.initialize(make_plan(run_id=run_id, steps=("dup", "dup")))
        run_directory = root / run_id
        assert run_directory.is_dir()
        assert list(run_directory.iterdir()) == []
        # The unpublished residue fails closed as corrupt, not absent.
        with pytest.raises(RuntimeError):
            backend.get_reader(run_id)
        # The ID is consumed: a later attempt is a duplicate reservation.
        with pytest.raises(FileExistsError):
            backend.initialize(make_plan(run_id=run_id))


class TestJsonRunStateBackendLookup:
    """Typed lookup errors, identity verification, and containment."""

    def test_missing_run_directory_raises_file_not_found(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        root.mkdir()
        backend = JsonRunStateBackend(str(root))
        with pytest.raises(FileNotFoundError):
            backend.get_reader(make_run_id(9))

    def test_occupied_non_directory_run_paths_fail_closed_as_corrupt(
        self, tmp_path: Path
    ) -> None:
        """Existing invalid entries are corrupt/unsafe state, never absence:
        only a truly absent run path keeps the contractual FileNotFoundError,
        while a regular file, a dangling symlink, or a symlink to a
        non-directory at an addressed run ID must fail closed as RuntimeError
        without deleting or overwriting the occupant."""
        root = tmp_path / "root"
        root.mkdir()
        backend = JsonRunStateBackend(str(root))
        regular_file = make_run_id(0)
        dangling_symlink = make_run_id(1)
        non_directory_symlink = make_run_id(2)

        (root / regular_file).write_text("occupied", encoding="utf-8")
        dangling_target = root / "no-such-target"
        os.symlink(str(dangling_target), root / dangling_symlink)
        victim = tmp_path / "victim-file"
        victim.write_text("occupied", encoding="utf-8")
        os.symlink(str(victim), root / non_directory_symlink)

        for run_id in (regular_file, dangling_symlink, non_directory_symlink):
            with pytest.raises(RuntimeError, match="not a directory"):
                backend.get_reader(run_id)

        # True absence is the only lookup that reports FileNotFoundError.
        with pytest.raises(FileNotFoundError):
            backend.get_reader(make_run_id(9))

        # Occupied entries are preserved: lookup observes, never cleans up.
        assert (root / regular_file).read_text(encoding="utf-8") == "occupied"
        assert os.readlink(root / dangling_symlink) == str(dangling_target)
        assert os.readlink(root / non_directory_symlink) == str(victim)

    @pytest.mark.parametrize(
        "malformed",
        ["short", "A" * 32, "g" * 32, "../escape", "", "0" * 31, "0" * 33, 42, None],
        ids=lambda value: repr(value),
    )
    def test_malformed_run_ids_are_rejected_before_filesystem_effects(
        self, tmp_path: Path, malformed: object
    ) -> None:
        root = tmp_path / "root"
        backend = JsonRunStateBackend(str(root))
        with pytest.raises(InvalidConfigurationError, match="run_id"):
            backend.get_reader(malformed)
        with pytest.raises(InvalidConfigurationError, match="run_id"):
            backend.initialize(make_plan(run_id=malformed))
        assert not root.exists()

    def test_run_id_mismatch_in_published_state_fails_closed(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        root = tmp_path / "root"
        run_a = make_run_id(0)
        run_b = make_run_id(1)
        backend = JsonRunStateBackend(str(root))
        backend.initialize(make_plan(run_id=run_a))
        # A coherent but differently-identified published run placed at the
        # addressed location must not be served under the requested ID.
        shutil.copytree(root / run_a, root / run_b)
        with pytest.raises(RuntimeError, match="does not match"):
            backend.get_reader(run_b)

    def test_corrupt_published_state_remains_a_runtime_error(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        root = tmp_path / "root"
        run_id = make_run_id(0)
        backend = JsonRunStateBackend(str(root))
        backend.initialize(make_plan(run_id=run_id))
        (root / run_id / "steps" / "step-b.json").unlink()
        with pytest.raises(RuntimeError):
            backend.get_reader(run_id)

    def test_symlinked_run_directory_lookup_fails_closed(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        root = tmp_path / "root"
        root.mkdir()
        real = tmp_path / "real"
        initialize_repo(real)
        os.symlink(real, root / make_run_id(0), target_is_directory=True)
        backend = JsonRunStateBackend(str(root))
        with pytest.raises(RuntimeError):
            backend.get_reader(make_run_id(0))


class TestJsonRunStateBackendListing:
    """Discovery lists only real published runs under the root."""

    def test_missing_root_lists_nothing_and_is_not_created(
        self, tmp_path: Path
    ) -> None:
        """A read-only discovery scan treats an absent root as empty.

        Listing must not create the root (or any component of it): an
        unused state location stays untouched until a run initializes.
        """
        root = tmp_path / "absent-root"
        backend = JsonRunStateBackend(str(root))
        assert backend.list_run_ids() == ()
        assert not root.exists()

    def test_symlinked_root_ancestor_fails_closed(self, tmp_path: Path) -> None:
        """Discovery rejects a symlink anywhere in the state-root chain."""
        real_parent = tmp_path / "real-parent"
        state_root = real_parent / "state"
        state_root.mkdir(parents=True)
        linked_parent = tmp_path / "linked-parent"
        linked_parent.symlink_to(real_parent, target_is_directory=True)
        backend = JsonRunStateBackend(str(linked_parent / "state"))

        with pytest.raises(RuntimeError, match="real directory, not a symlink"):
            backend.list_run_ids()

    def test_partial_reservations_and_non_run_entries_are_ignored(
        self, tmp_path: Path, fixed_clock: None
    ) -> None:
        """Only directories carrying a real ``run.json`` marker are runs.

        An empty reservation (a failed initializer's residue), a partially
        initialized directory without ``run.json``, stray files (whether
        ID-shaped or not), and non-ID directory names are all silently
        omitted rather than rejected.
        """
        root = tmp_path / "root"
        published = make_run_id(0)
        backend = JsonRunStateBackend(str(root))
        backend.initialize(make_plan(run_id=published))
        # Empty reservation: reserved but nothing ever published inside it.
        (root / make_run_id(1)).mkdir()
        # Partial initialization: step documents' parent exists but the
        # publication marker was never written.
        (root / make_run_id(2) / "steps").mkdir(parents=True)
        # Stray files: one occupying an ID-shaped name, one plainly named.
        (root / make_run_id(3)).write_text("stray", encoding="utf-8")
        (root / "stray-notes.txt").write_text("stray", encoding="utf-8")
        # Non-run directory name.
        (root / "not-a-run-id").mkdir()
        assert backend.list_run_ids() == (published,)


class TestJsonRunStateBackendCancellation:
    """Durable cancellation-request control records under the root."""

    def test_cancel_request_survives_backend_reconstruction(
        self, tmp_path: Path
    ) -> None:
        """A recorded request outlives the backend instance that wrote it.

        The cross-process cancellation case depends on the control
        record being filesystem state, not backend memory: a freshly
        constructed backend over the same root must observe the recorded
        request, its original timestamp, and its escalated force
        exactly, with the record stored at the documented
        ``<state_dir>/<run_id>/cancel.json`` location.
        """
        root = tmp_path / "cancel-root"
        run_id = make_run_id(0)
        writer = JsonRunStateBackend(str(root))
        writer.initialize(make_plan(run_id=run_id))

        assert writer.get_cancel_request(run_id) is None
        recorded = writer.request_cancel(run_id, force=True)
        assert (root / run_id / "cancel.json").is_file()

        reopened = JsonRunStateBackend(str(root))
        assert reopened.get_cancel_request(run_id) == recorded


class TestJsonRunStateBackendFailureSemantics:
    """Ordinary pre-publication failures versus potentially committed ones."""

    def test_pre_publication_failure_preserves_residue_and_raises_plain_oserror(
        self,
        tmp_path: Path,
        fixed_clock: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        root = tmp_path / "root"
        run_id = make_run_id(0)
        run_directory = root / run_id
        backend = JsonRunStateBackend(str(root))
        real_write = state._atomic_write_json

        def conditional(
            destination: Any,
            document: Mapping[str, Any],
            tmp_dir: Any,
            **kwargs: Any,
        ) -> None:
            if destination.name != "run.json":
                raise OSError(errno.EROFS, "injected step publication failure")
            real_write(destination, document, tmp_dir, **kwargs)

        monkeypatch.setattr(state, "_atomic_write_json", conditional)
        with pytest.raises(OSError) as excinfo:
            backend.initialize(make_plan(run_id=run_id))
        assert "potentially committed" not in str(excinfo.value)
        # The reservation residue is preserved: children exist, the
        # publication marker does not, and no logs/ was created.
        assert (run_directory / "steps").is_dir()
        assert (run_directory / ".tmp").is_dir()
        assert not (run_directory / "run.json").exists()
        assert not (run_directory / "logs").exists()
        # The run is unopenable and the ID is consumed.
        with pytest.raises(RuntimeError):
            backend.get_reader(run_id)
        with pytest.raises(FileExistsError):
            backend.initialize(make_plan(run_id=run_id))

    def test_post_publication_sync_failure_remains_potentially_committed(
        self,
        tmp_path: Path,
        fixed_clock: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A durability-sync failure after ``run.json`` publication surfaces as
        potentially committed: the run stays openable and is never cleaned."""
        root = tmp_path / "root"
        run_id = make_run_id(0)
        run_directory = root / run_id
        backend = JsonRunStateBackend(str(root))
        real_sync = state._fsync_descriptor

        def exploding_sync(descriptor: int) -> None:
            if run_directory.exists() and (run_directory / "run.json").exists():
                identity = os.fstat(descriptor)
                run_identity = os.stat(run_directory)
                if (identity.st_dev, identity.st_ino) == (
                    run_identity.st_dev,
                    run_identity.st_ino,
                ):
                    raise OSError(errno.EIO, "injected post-publication sync failure")
            real_sync(descriptor)

        monkeypatch.setattr(state, "_fsync_descriptor", exploding_sync)
        with pytest.raises(OSError) as excinfo:
            backend.initialize(make_plan(run_id=run_id))
        assert "potentially committed" in str(excinfo.value)
        # run.json was published; per the by-contract carve-out the run is
        # treated as committed: it is openable through backend lookup.
        assert (run_directory / "run.json").is_file()
        reader = backend.get_reader(run_id)
        assert reader.snapshot().plan.run_id == run_id
        # A later initialization of the same ID is still a duplicate.
        with pytest.raises(FileExistsError):
            backend.initialize(make_plan(run_id=run_id))

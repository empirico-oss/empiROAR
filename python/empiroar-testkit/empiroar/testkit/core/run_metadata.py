"""Unambiguous run-metadata selection for output readers.

A single output directory may hold several ``*_run__<run_id>.jsonl`` sidecars for
two unrelated reasons, and the difference decides what a metric may be computed
from:

*Several calls of one materialization.* A tool asset may invoke its tool more
than once -- ``WgrInvocationStrategy`` runs once per population -- and every
call writes its own sidecar into the shared output root. All of them describe
the asset, so all of them belong in its metrics.

*Runs that merely share a tree.* Repeated runs write into the same tree, and
consolidating tiles collect sidecars from every merged run. Those describe
something else entirely.

Selecting ``records[0]`` cannot tell the two apart, so it attributes an
arbitrary run's duration and failure counts to the run under inspection.
:func:`resolve_run_metadata` therefore refuses to choose, and
:func:`select_run_metadata_records` resolves the question by name instead:
callers that know which runs they performed pass them, and a materialization
records them in the output directory (:func:`write_tool_runs_marker`) so readers
that arrive later -- asset checks, which receive an ``OutputReader``, and
promoted baselines, which are just retained directories -- can name them too.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from upath import UPath

from empiroar.testkit.core.paths import PathLike, to_upath

TOOL_RUNS_MARKER = ".testkit-tool-runs.json"


class RunMetadataError(Exception):
    """Base for run-metadata selection failures.

    Deliberately **not** a ``ValueError``. These errors exist to stop a run's
    metrics being attributed to a different run, so they must not be absorbed by
    the broad ``except ValueError`` clauses that predate them: two Dagster seams
    (``dagster/checks.py``, ``dagster/component.py``) caught ``ValueError`` and
    substituted a default ``EnvironmentClass``, silently restoring the very
    misattribution this module was added to prevent. Handlers that mean to
    tolerate a run-metadata failure must now name it.
    """


class AmbiguousRunMetadataError(RunMetadataError):
    """Raised when a directory holds several sidecars and no ``run_id`` was given."""


class MissingRunMetadataError(RunMetadataError):
    """Raised when a directory holds no run-metadata sidecar."""


@runtime_checkable
class _RunMetadataSource(Protocol):
    """The accessor surface this module depends on.

    ``to_records`` alone identifies an accessor: single-run outputs expose a bare
    record with neither method, and some test doubles implement only this one.
    """

    def to_records(self) -> Any: ...


def run_metadata_accessor(reader: object) -> Any | None:
    """The run-metadata accessor a reader exposes, or ``None`` if it has none.

    Readers whose output carries no run metadata (``RoarDataset`` until convert
    writes run envelopes) have no ``metadata`` attribute at all, so a plain
    attribute read would raise ``AttributeError`` where callers expect the
    "nothing to select from" outcome.

    Args:
        reader: An output reader.
    """
    return getattr(reader, "metadata", None)


def resolve_run_metadata(accessor: Any, *, run_id: str | None, output_path: str) -> Any:
    """Return the sidecar for ``run_id``, or the only one present.

    Args:
        accessor: A ``MetadataAccessor``-like object exposing ``to_records``.
        run_id: The run whose metadata is wanted. When ``None`` the directory
            must hold exactly one sidecar.
        output_path: Output root, used only for error messages.

    Returns:
        The typed run-metadata record, or ``None`` when no accessor exists.

    Raises:
        TypeError: ``accessor`` is not a run-metadata accessor. Bare records
            from custom readers are the caller's concern; ``dagster/io.py``
            handles that case before calling here so this function's guarantee
            holds for every other caller.
        AmbiguousRunMetadataError: ``run_id`` is ``None`` and several sidecars exist.
        MissingRunMetadataError: No sidecar exists under ``output_path``.
    """
    if accessor is None:
        return None

    if not isinstance(accessor, _RunMetadataSource):
        msg = (
            "resolve_run_metadata expects a run-metadata accessor exposing "
            f"to_records(), got {type(accessor).__name__}"
        )
        raise TypeError(msg)

    # Addressing the sidecar by name is one object read and cannot pick a
    # neighbour. Accessors without ``get`` (test doubles) fall through to the
    # scan below, which still refuses to choose between several records.
    if run_id is not None:
        getter = getattr(accessor, "get", None)
        if getter is not None:
            return getter(run_id)

    records = list(accessor.to_records())
    if not records:
        raise MissingRunMetadataError(f"no run metadata under {output_path}")
    if len(records) > 1:
        found = ", ".join(sorted(_record_run_id(record) for record in records))
        raise AmbiguousRunMetadataError(
            f"{len(records)} run-metadata sidecars under {output_path} "
            f"({found}); pass an explicit run_id to select one"
        )
    return records[0]


def select_run_metadata_records(
    accessor: Any,
    *,
    run_ids: Sequence[str] | None = None,
    output_path: str,
) -> list[Any]:
    """Return every sidecar belonging to one materialization.

    Unlike :func:`resolve_run_metadata` this admits more than one record, because
    an asset that invokes its tool once per population legitimately produced one
    each. What it does not admit is a record it cannot attribute: the runs are
    named, either by the caller or by the marker the materialization left in the
    directory, so a neighbouring run's sidecar is excluded rather than averaged
    in.

    Args:
        accessor: A ``MetadataAccessor``-like object exposing ``to_records``.
        run_ids: The tool runs this materialization performed. When omitted the
            directory's marker is consulted, and failing that the single-sidecar
            contract of :func:`resolve_run_metadata` applies.
        output_path: Output root; read for the marker and quoted in errors.

    Returns:
        One record per named run, in the order the runs were given, or the
        directory's sole record when no runs are named.

    Raises:
        TypeError: ``accessor`` is not a run-metadata accessor.
        AmbiguousRunMetadataError: No runs are named and several sidecars exist.
        MissingRunMetadataError: A named run has no sidecar, or the directory
            holds none at all.
    """
    if accessor is None:
        return []

    if not isinstance(accessor, _RunMetadataSource):
        msg = (
            "select_run_metadata_records expects a run-metadata accessor exposing "
            f"to_records(), got {type(accessor).__name__}"
        )
        raise TypeError(msg)

    resolved = tuple(run_ids) if run_ids else read_tool_runs_marker(output_path)
    if not resolved:
        return [resolve_run_metadata(accessor, run_id=None, output_path=output_path)]
    return _records_for_run_ids(accessor, run_ids=resolved, output_path=output_path)


def _records_for_run_ids(
    accessor: Any,
    *,
    run_ids: Sequence[str],
    output_path: str,
) -> list[Any]:
    """Address one sidecar per run id, refusing to return a partial set."""
    getter = getattr(accessor, "get", None)
    if getter is None:
        # Accessors without ``get`` (test doubles) can still be indexed by the
        # run id each record carries; the scan is the fallback, not the contract.
        by_run_id = {_record_run_id(record): record for record in accessor.to_records()}

        def lookup(run_id: str) -> Any | None:
            return by_run_id.get(run_id)
    else:

        def lookup(run_id: str) -> Any | None:
            try:
                return getter(run_id)
            except FileNotFoundError:
                return None

    records: list[Any] = []
    missing: list[str] = []
    for run_id in run_ids:
        record = lookup(run_id)
        if record is None:
            missing.append(run_id)
        else:
            records.append(record)

    if missing:
        found = ", ".join(sorted(missing))
        raise MissingRunMetadataError(
            f"{len(missing)} of {len(run_ids)} named tool runs have no sidecar "
            f"under {output_path} ({found}); aggregating the remainder would "
            f"under-report every summed metric"
        )
    return records


def write_tool_runs_marker(
    output_path: PathLike,
    run_ids: Sequence[str],
) -> UPath | None:
    """Record which tool runs produced ``output_path``.

    The ids have to travel with the bytes because most readers never see the
    ``OutputHandle`` that carried them: an asset check receives an
    ``OutputReader``, and a promoted baseline is a retained directory that
    outlives the run which wrote it. Without the marker such a reader cannot
    distinguish an asset's own per-population sidecars from a neighbour's.

    Args:
        output_path: Output root the marker is written into.
        run_ids: Tool runs the materialization performed.

    The root is coerced through ``to_upath`` rather than ``pathlib.Path`` to
    support s3:// paths.

    Returns:
        The marker path, or ``None`` when there is nothing to record.
    """
    if not run_ids:
        return None
    root = to_upath(output_path)
    marker = root / TOOL_RUNS_MARKER
    marker.write_text(
        json.dumps({"tool_run_ids": list(run_ids)}, sort_keys=True),
        encoding="utf-8",
    )
    return marker


def read_tool_runs_marker(output_path: PathLike) -> tuple[str, ...]:
    """Tool run ids recorded for ``output_path``, or ``()`` when unmarked.

    Absence is ordinary rather than exceptional -- directories testkit did not
    write, and outputs that predate the marker, simply fall back to the
    single-sidecar contract -- so an unreadable or malformed marker is treated
    the same way instead of failing a run over metadata about metadata.
    """
    marker = to_upath(output_path) / TOOL_RUNS_MARKER
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    if not isinstance(payload, dict):
        return ()
    run_ids = payload.get("tool_run_ids")
    if not isinstance(run_ids, list):
        return ()
    return tuple(str(run_id) for run_id in run_ids)


def _record_run_id(record: Any) -> str:
    return str(getattr(record, "run_id", "<unknown>"))

"""Atomic local export of run logs with a publishing manifest.

The export path owns the only durable, certified publication: staged
``.{name}.{uuid4}.tmp`` files published by an atomic no-clobber hard link
(``overwrite=False``) or by atomic replacement (``overwrite=True``). The
manifest is written last and is the single thing that certifies an export;
any failure removes it, so a partial export is never certified. Object
storage is never modified -- an export only reads the reader's snapshot,
every digest is computed while the bytes are staged, and the manifest
certifies the :class:`~empiroar.results.run_logs.CopyResult` of that stream
(bytes, sha256, availability), so a deadline-truncated copy is recorded
``incomplete`` and never certified complete.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from empiroar.results import LogAvailability, LogExportError

from empiroar.workflows.batching import _percent_encode_token

if TYPE_CHECKING:
    from empiroar.results.run_logs._reader import CopyResult

    from empiroar.workflows.runs import StepRun

#: The exact no-clobber refusal message, one constant so the wording
#: cannot drift between the two raising sites.
_EXPORT_NO_HARDLINK_MESSAGE = (
    "this destination does not support atomic no-clobber publication "
    "(hard links); export to a local filesystem that does, or pass "
    "overwrite=True to use atomic replacement"
)

#: The sha256 of the empty byte string, recorded for steps exported with no
#: log file (DISABLED / IDENTITY_UNAVAILABLE).
_EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def _fsync_directory(path: Path) -> None:
    """Best-effort directory fsync (some platforms refuse)."""
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def publish_file(
    tmp: Path,
    target: Path,
    *,
    overwrite: bool,
) -> Path:
    """Publish one staged file at ``target`` atomically.

    ``overwrite=True`` uses ``os.replace`` (atomic replacement).
    ``overwrite=False`` uses ``os.link(tmp, target)`` then unlinks the temp
    file: ``link`` refuses an existing target atomically, so a file that
    appears after any earlier check is never clobbered -- there is no
    stat-then-replace window. There is deliberately **no** fallback: when
    the destination cannot hard-link (``os.link`` raises an ``OSError``
    other than ``FileExistsError``, e.g. ``EPERM``/``EXDEV``, or the
    attribute is missing) the temp file is removed and the
    :class:`~empiroar.results.exceptions.LogExportError` is raised with the
    original error kept as the cause. Nothing is ever partially published at
    the target path, and the directory is fsynced best-effort afterwards.

    Args:
        tmp: the already-staged, written and fsynced temp file.
        target: the final target path.
        overwrite: ``True`` for atomic replacement, ``False`` for the
            no-clobber hard-link publication.

    Returns:
        The published target path.

    Raises:
        FileExistsError: a no-clobber publication found a live target.
        LogExportError: the destination cannot publish atomically without
            overwriting (no hard-link support), with the cause kept.
    """
    tmp = Path(tmp)
    target = Path(target)
    try:
        if overwrite:
            os.replace(str(tmp), str(target))
        else:
            try:
                os.link(str(tmp), str(target))
            except FileExistsError:
                raise
            except (OSError, AttributeError) as error:
                raise LogExportError(
                    str(target), _EXPORT_NO_HARDLINK_MESSAGE
                ) from error
            tmp.unlink(missing_ok=True)
    except Exception:
        # Rule 1: no failure path leaves the staged temp file behind.
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    _fsync_directory(target.parent)
    return target


def _stage(path: Path, writer: Any) -> None:
    """Write, flush and fsync ``writer``'s bytes into ``path`` (rule 1).

    Any failure removes the staged temp before re-raising: no failure path
    leaves a ``.{name}.{uuid}.tmp`` behind in the destination.
    """
    try:
        with open(path, "wb") as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _stage_file_copy(reader: Any, staged: Path) -> "CopyResult":
    """Stage one reader snapshot's raw bytes at ``staged``.

    The streamed :class:`~empiroar.results.run_logs.CopyResult` is returned
    so the caller certifies exactly what was copied -- bytes, inline sha256
    and end-state availability -- instead of re-reading the published file
    (which could hash a concurrently replaced target, and could not see a
    deadline-truncated copy at all). Any failure removes the staged temp
    and re-raises.

    Args:
        reader: the :class:`~empiroar.results.RunLogReader` to copy from.
        staged: the temp path to write the snapshot's bytes to.

    Returns:
        The copy outcome: bytes, digest, availability and detail.

    Raises:
        LogRetrievalError: on a transport or permission failure (the temp
            is removed first).
    """
    copy: CopyResult | None = None

    def stream_into(handle: Any) -> None:
        nonlocal copy
        copy = reader.copy_to(handle)

    _stage(staged, stream_into)
    assert copy is not None, "the staged writer always runs the copy"
    return copy


def export_run_logs(
    directory: str | os.PathLike[str],
    *,
    overwrite: bool,
    run_id: str,
    tool_name: str,
    steps: Sequence[StepRun],
) -> Path:
    """Export every step's current snapshot plus a certifying manifest.

    Order is fixed: preflight (``overwrite=False`` only),
    de-certify (``overwrite=True`` only), step files, manifest last. The
    manifest is only ever written after every step file has been published;
    a failure at any point re-raises and leaves no manifest, so a partial
    export can never be certified. Steps that are ``DISABLED`` or
    ``IDENTITY_UNAVAILABLE`` get no log file and appear in the manifest with
    their availability -- recorded, never silently skipped. The step-key
    encoding reuses the shared percent-encode rule, so caller-controlled
    step keys can never alter the export layout through separators or
    traversal.

    Args:
        directory: the destination directory; created when missing.
        overwrite: ``True`` replaces an existing export atomically; ``False``
            refuses before staging anything when any target or the manifest
            already exists.
        run_id: the run identity recorded by the plan.
        tool_name: the tool identity recorded by the plan.
        steps: the step views, in plan order.

    Returns:
        The export directory.

    Raises:
        FileExistsError: a preflight or no-clobber publication conflict.
        LogRetrievalError: a transport or permission failure while copying.
        LogExportError: the destination cannot publish atomically without
            overwriting under ``overwrite=False``.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    targets = {
        step.step_key: directory / f"{_percent_encode_token(step.step_key)}.log"
        for step in steps
    }

    if not overwrite:
        existing = [
            candidate
            for candidate in [*targets.values(), manifest_path]
            if candidate.exists()
        ]
        if existing:
            raise FileExistsError(
                f"refusing to export: {existing[0]!s} already exists "
                "(pass overwrite=True to replace an existing export)"
            )
    else:
        if manifest_path.exists():
            manifest_path.unlink()
            _fsync_directory(directory)

    entries: list[dict[str, Any]] = []
    for step in steps:
        target = targets[step.step_key]
        entry = _export_step(step, target, overwrite=overwrite)
        entries.append(entry)

    manifest = {
        "manifest_version": 1,
        "export_id": str(uuid.uuid4()),
        "workflow_run_id": run_id,
        "tool_name": tool_name,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "steps": entries,
    }
    staged = directory / f".manifest.json.{uuid.uuid4()}.tmp"
    _stage(
        staged,
        lambda handle: handle.write(
            json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
        ),
    )
    publish_file(staged, manifest_path, overwrite=overwrite)
    return directory


def _export_step(
    step: StepRun,
    target: Path,
    *,
    overwrite: bool,
) -> dict[str, Any]:
    """One step's snapshot export and its manifest entry.

    The entry certifies the streamed copy (bytes, inline sha256, end-state
    availability) -- never the pre-copy status alone -- so a copy that was
    cut short by its deadline is recorded ``incomplete`` and is never
    certified ``complete``. The pre-copy status still supplies the terminal
    semantics (``COMPLETE``/``PARTS_ONLY``/``NOT_PRODUCED``) when the copy
    delivered everything that status saw.
    """
    status = step.get_log_status()
    availability = status.availability
    if availability in (
        LogAvailability.DISABLED,
        LogAvailability.IDENTITY_UNAVAILABLE,
    ):
        return {
            "step_key": step.step_key,
            "file": None,
            "source_uri": status.uri,
            "availability": availability.value,
            "step_status": status.step_status,
            "bytes": 0,
            "sha256": _EMPTY_SHA256,
            "complete": False,
        }
    location = step._require_log_location()
    reader = step._open_reader(location)
    staged = target.parent / f".{target.name}.{uuid.uuid4()}.tmp"
    copy = _stage_file_copy(reader, staged)
    publish_file(staged, target, overwrite=overwrite)

    if copy.availability is LogAvailability.INCOMPLETE:
        entry_availability = LogAvailability.INCOMPLETE
    elif copy.bytes >= status.bytes_available or availability in (
        LogAvailability.WAITING,
        LogAvailability.NOT_PRODUCED,
    ):
        # Everything the status saw was delivered (or there was nothing to
        # copy): the pre-copy status is the authority for the step's
        # terminal semantics.
        entry_availability = availability
    elif availability in (LogAvailability.COMPLETE, LogAvailability.PARTS_ONLY):
        # A terminal step whose copy came up short without a deadline
        # expiry: the frozen read stopped at a gap, so only parts are there.
        entry_availability = LogAvailability.PARTS_ONLY
    else:
        entry_availability = copy.availability
    detail = copy.detail
    if entry_availability is LogAvailability.INCOMPLETE and detail is None:
        detail = "the copy deadline expired before the end"
    # `complete` certifies that the copy reached the frozen end of a log
    # whose recorded state is COMPLETE -- a truncated copy never certifies.
    return {
        "step_key": step.step_key,
        "file": target.name,
        "source_uri": status.uri,
        "availability": entry_availability.value,
        "step_status": status.step_status,
        "bytes": copy.bytes,
        "sha256": copy.sha256,
        "complete": entry_availability is LogAvailability.COMPLETE,
        **({"detail": detail} if detail is not None else {}),
    }

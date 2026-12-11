"""Segmented and growing-file run-log reader, in ``empiroar.results``.

One shared reader serves workflow log observation from every layer. It reads
the writer's layout — cloud logs arrive as ``{final}.d/part-NNNNNN.log`` parts
and are finally published as the single ``{final}`` object; local logs are a
file written at its final name and appended to — and never lets Python derive
naming (that stays in Rust, via :class:`RunLogLocation`).

Every iterator owns one :class:`RunLogCursor` session, so two readers (or two
``get_logs()`` calls) over the same step are independent. Bounds
are enforced here: deadline-aware per-attempt retries with the module's fixed
constants, at most ``RANGE_CHUNK`` per range read, and the fixed-chunk
locate-then-stream tail so a ``tail=`` never loads a whole log.

Cursor contract
---------------

- Byte offsets are global across the parts-to-final transition: the final
  object continues the exact byte stream the parts carried, so switching at
  the same offset is loss- and duplicate-free.
- A failed fetch never advances the cursor; a listed-but-missing part does
  not either, and triggers an immediate final-object check (publication race).
- A gap in part numbers stops the read at the contiguous run; the reader does
  not guess why, and ``detail`` names the missing part.
- ``FileNotFoundError`` means absence. Any other store error is a
  :class:`~empiroar.results.exceptions.LogRetrievalError`; a 403 is never
  treated as empty.

Deadline rule
-------------

``_with_retries`` starts no attempt once less than ``MIN_ATTEMPT_WINDOW``
remains, caps each backoff at the time left, and keeps the last cause. A
failure causes a ``LogRetrievalError`` when the attempts or the budget run
out; the budget alone (no failure) surfaces as ``LogBudgetExpired``, which
snapshots and the copy turn into a received prefix with ``INCOMPLETE``.
"""

from __future__ import annotations

import codecs
import hashlib
import os
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, BinaryIO, TypeVar, cast

import empiroar.core._empiroar as _ext
from empiroar.results.exceptions import LogRetrievalError, LogsUnavailableError
from empiroar.results.filesystem import ResultStorage
from empiroar.results.run_logs._model import LogAvailability, LogStatus, RunLogLocation

if TYPE_CHECKING:
    from obstore.store import ObjectStore

# --- Deadline-aware bounds. Writer-bound, not caller-bound:
# the logs store is constructed with per-attempt timeouts and obstore's
# retries disabled, so the reader's loop sees the whole budget and decides
# whether another attempt starts.
#
# The tunables below are re-exported from ``empiroar.results`` (the
# sanctioned root for this package's public names) so cross-package viewers
# -- empiroar-workflows' console/notebook log viewers -- consume the same
# protocol constants without reaching into this private module.
ATTEMPT_TIMEOUT = 10.0
MAX_ATTEMPTS = 3
BACKOFF = (0.5, 1.0)
REQUEST_BUDGET = 30.0
DRAIN_BUDGET = 60.0
MIN_ATTEMPT_WINDOW = 1.0
RANGE_CHUNK = 1 << 20  # 1 MiB
# Tail scan chunk: fixed, never grows. Byte-level reverse scans use this; a
# multibyte UTF-8 sequence never contains 0x0A, so newline scanning at chunk
# boundaries is safe without decoding.
TAIL_SCAN_CHUNK = 64 * 1024
CLOUD_MIN_REFRESH = 5.0
LOCAL_MIN_REFRESH = 1.0

_PART_PATTERN = re.compile(r"part-(\d{6})\.log")

_LOGS_CLIENT_OPTIONS = {
    "timeout": f"{ATTEMPT_TIMEOUT:g}s",
    "connect_timeout": "5s",
    "read_timeout": f"{ATTEMPT_TIMEOUT:g}s",
}
_LOGS_RETRY_CONFIG = {"max_retries": 0}


class LogBudgetExpired(Exception):
    """The read budget ran out with no failure to report.

    The reader's internal budget-expiry signal: every bounded
    read carries an attempt budget, and when that budget alone expires --
    no transport or permission failure was observed -- the reader raises
    this instead of inventing an error. Consumers convert it, never
    propagate it: :meth:`RunLogReader.snapshot` and
    :meth:`RunLogReader.copy_to` keep the received prefix and report
    ``INCOMPLETE``, :meth:`RunLogReader.follow` raises ``TimeoutError``
    under a caller deadline (or keeps polling without one), and the
    workflow log viewers mark the step exhausted. It never escapes the
    reader's own public methods; workflow code catches it from cursor
    polls through the public ``empiroar.results`` re-export.
    """


def _store_keys(location: RunLogLocation) -> tuple[str, str]:
    """Return ``(final_key, parts_prefix_key)`` in obstore key space.

    For cloud URIs the key is the bucket-relative path (scheme and bucket
    stripped, per the Rust ``strip_scheme_and_bucket`` rule); for local URIs
    it is the object name, because the local store is rooted at the logs
    directory.
    """
    assert location.final_uri is not None, "no log URI resolved"
    object_name = location.object_name
    if location.is_cloud:
        rest = location.final_uri.partition("://")[2]
        _, _, bucket_relative = rest.partition("/")
        prefix, _, _ = bucket_relative.rpartition("/")
        final_key = f"{prefix}/{object_name}" if prefix else object_name
    else:
        final_key = object_name
    return final_key, f"{final_key}.d/"


class _LazyLocalStore:
    """Store stand-in for a local ``logs/`` directory that may not exist yet.

    The writer creates its ``logs/`` directory when the tool starts, so a
    reader can be built before that happens (an immediately reopened run, a
    poll started right after submission, a follower on a queued step).
    ``LocalStore`` cannot be constructed over a nonexistent prefix, and the
    store is resolved once per reader -- so a reader pinned to absence would
    never see the log even after the writer creates it. This stand-in models
    absence with ``FileNotFoundError`` (exactly like an empty real store,
    keeping ``WAITING``/``NOT_PRODUCED`` reporting honest) and builds the
    real store on the first call that finds the directory in place. The read
    side never creates the directory: log reading must not write.
    """

    def __init__(self, root: str) -> None:
        self._root = root
        self._store: ObjectStore | None = None

    def _real(self) -> ObjectStore:
        if self._store is None:
            if not os.path.isdir(self._root):
                raise FileNotFoundError(self._root)
            self._store = ResultStorage.from_local(self._root).store
        return self._store

    def head(self, key: str) -> Any:
        return self._real().head(key)

    def list(self, prefix: str) -> Any:
        return self._real().list(prefix)

    def get_range(self, key: str, *, start: int, end: int) -> Any:
        return self._real().get_range(key, start=start, end=end)


def _logs_store(location: RunLogLocation) -> ObjectStore:
    """Build the dedicated bounded logs store for ``location``.

    Uses the existing ``ResultStorage`` constructors so credential conventions
    stay in ``filesystem.py``, overriding the client options with the fixed
    per-attempt bounds and disabling obstore's own retries (the reader's
    deadline-aware loop owns retries). Local stores are lazy (see
    :class:`_LazyLocalStore`): the directory may appear after this reader.
    """
    spec = _ext.extract_filesystem_spec(location.logs_dir)
    client_options = cast(
        "Any",
        {**cast("dict[str, str]", spec.client_options), **_LOGS_CLIENT_OPTIONS},
    )
    if spec.scheme == _ext.Scheme.Gcs:
        if not spec.bucket:
            raise ValueError("bucket is required for GCS paths")
        return ResultStorage.from_gcs(
            bucket=spec.bucket,
            root_prefix=spec.root_prefix,
            client_options=client_options,
            retry_config=cast("Any", _LOGS_RETRY_CONFIG),
        ).store
    if spec.scheme == _ext.Scheme.S3:
        if not spec.bucket:
            raise ValueError("bucket is required for S3 paths")
        return ResultStorage.from_s3(
            bucket=spec.bucket,
            root_prefix=spec.root_prefix,
            client_options=client_options,
            retry_config=cast("Any", _LOGS_RETRY_CONFIG),
        ).store
    return cast("ObjectStore", _LazyLocalStore(spec.root_prefix))


def _run_with_retries(
    op: Callable[[], _T],
    *,
    deadline: float,
    uri: str,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> _T:
    """The deadline-aware attempt loop, shared by the reader and the probe.

    Start no attempt once less than ``MIN_ATTEMPT_WINDOW`` remains, cap each
    backoff at the time left, and keep the last cause.

    ``FileNotFoundError`` passes through as absence (no retry: absence is
    not transient). Every other error becomes a ``LogRetrievalError`` when
    the attempts or the budget run out with a cause; the budget alone (no
    failure) raises ``LogBudgetExpired``.
    """
    failures = 0
    cause: BaseException | None = None
    while True:
        remaining = deadline - clock()
        if remaining < MIN_ATTEMPT_WINDOW:
            if cause is not None:
                raise LogRetrievalError(uri, cause) from cause
            raise LogBudgetExpired
        try:
            return op()
        except FileNotFoundError:
            raise
        except Exception as error:
            # Fail closed: a permission/transport failure (obstore
            # BaseError) is never silence or emptiness.
            cause = error
            failures += 1
            if failures >= MAX_ATTEMPTS:
                raise LogRetrievalError(uri, cause) from cause
            delay = min(BACKOFF[failures - 1], remaining)
            if remaining - delay >= MIN_ATTEMPT_WINDOW:
                sleep(delay)


@dataclass(frozen=True, slots=True)
class _CursorStart:
    """The located start for a tail cursor, from the reverse scan phase."""

    part: int | None = None
    offset_in_part: int = 0
    prefix_size: int = 0
    offset: int = 0


@dataclass(frozen=True, slots=True)
class _FrozenBounds:
    """Point-in-time read bounds for one snapshot or tail locate.

    ``final_size`` is the frozen end of the final object (or a local file);
    ``parts`` and ``max_part`` freeze the contiguous part run instead. ``gap``
    names the first missing part when a larger one was listed.
    """

    final_size: int | None = None
    parts: dict[int, int] = field(default_factory=dict)
    max_part: int = 0
    gap: int | None = None


@dataclass(frozen=True, slots=True)
class CopyResult:
    """The outcome of one bounded raw-byte copy (:meth:`RunLogReader.copy_to`).

    Attributes:
        bytes: raw bytes copied.
        sha256: hex digest of those bytes, computed while streaming.
        availability: the read's end state.
        detail: an extra note (e.g. the missing part that ended a run).
    """

    bytes: int
    sha256: str
    availability: LogAvailability
    detail: str | None


_T = TypeVar("_T")


class RunLogCursor:
    """One independent read position over a :class:`RunLogReader` location.

    Holds the next part number (or byte offset), the global byte offset (the
    parts-to-final coordinate that keeps transitions loss- and duplicate-free),
    a fresh incremental UTF-8 decoder, and the unfinished-line buffer. Each
    ``cursor()`` call builds a new one, so iterators never share state.
    """

    def __init__(
        self,
        reader: RunLogReader,
        start: _CursorStart | None,
        frozen: _FrozenBounds | None,
    ) -> None:
        self._reader = reader
        self._location = reader._location
        self._store = reader._store
        self._final_key = reader._final_key
        self._parts_key = reader._parts_key
        self._is_cloud = reader._location.is_cloud
        self._frozen: _FrozenBounds | None = frozen
        self.bytes_consumed = 0
        self.availability = LogAvailability.WAITING
        self.detail: str | None = None

        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._line: list[str] = []
        self._finished = False

        self._mode = "local" if not self._is_cloud else "parts"
        self._part = 1
        self._offset_in_part = 0
        self._prefix_size = 0
        self._offset = 0
        if start is not None:
            if start.part is not None:
                self._mode = "parts"
                self._part = start.part
                self._offset_in_part = start.offset_in_part
                self._prefix_size = start.prefix_size
                self.bytes_consumed = start.prefix_size + start.offset_in_part
            else:
                self._mode = "local" if not self._is_cloud else "final"
                self._offset = start.offset
                self.bytes_consumed = start.offset
        elif (
            frozen is not None
            and frozen.final_size is not None
            and self._mode == "parts"
        ):
            self._mode = "final"

    # -- shared read primitives -----------------------------------------------

    def resume_live(self) -> None:
        """Release frozen history bounds for a viewer that explicitly follows.

        Tail location freezes the historical end to find a stable line start.
        Following keeps that start, byte offset and decoder, but must observe
        later appends/publication. Snapshot consumers never call this method,
        so their bounds remain finite. For example::

            cursor = reader.cursor(tail=100)
            cursor.resume_live()
            lines = cursor.poll(deadline=deadline)

        Args:
            None. Only this cursor's bounds change; sibling sessions are independent.
        """
        self._frozen = None

    def _head(self, key: str, deadline: float, uri: str) -> int | None:
        """Size of ``key``, or ``None`` when absent."""
        try:
            head = self._reader._with_retries(
                lambda: self._store.head(key), deadline=deadline, uri=uri
            )
        except FileNotFoundError:
            return None
        return int(cast("Any", cast("dict[str, object]", head).get("size")))

    def _list(self, deadline: float) -> dict[int, int]:
        """Listed part sizes keyed by part number (only ``part-NNNNNN.log``)."""
        sizes: dict[int, int] = {}
        try:
            listed = self._reader._with_retries(
                lambda: self._store.list(self._parts_key),
                deadline=deadline,
                uri=self._location.parts_prefix or self._parts_key,
            )
        except FileNotFoundError:
            return {}
        for chunk in listed:  # type: ignore[union-attr]
            entries = chunk if isinstance(chunk, list) else [chunk]
            for obj in entries:
                record = cast("Any", obj)
                name = cast("str", record["path"]).rsplit("/", 1)[-1]
                match = _PART_PATTERN.match(name)
                if match:
                    sizes[int(match.group(1))] = int(cast("Any", record.get("size")))
        return sizes

    def _range(self, key: str, start: int, end: int, deadline: float) -> bytes:
        """A bounded range read with retries; a failure raises or is absence.

        Never issues an empty range: an offset at the object's size needs no
        request (obstore rejects zero-length ranges).
        """
        if start >= end:
            return b""
        return bytes(
            self._reader._with_retries(
                lambda: self._store.get_range(key, start=start, end=end),
                deadline=deadline,
                uri=key,
            )
        )

    def _part_key(self, number: int) -> str:
        return f"{self._parts_key}part-{number:06d}.log"

    # -- raw forward read (parts, final, local, transitions) ---------------------

    def read_raw(self, *, max_bytes: int = RANGE_CHUNK, deadline: float) -> bytes:
        """Read forward up to ``max_bytes`` of raw bytes before ``deadline``.

        The shared transport for line polls and raw copies: the final-object
        check first on every refresh, the contiguous part run, gap stops, the
        published-mid-read transition, and frozen bounds. Never advances the
        cursor on a failed fetch.

        Args:
            max_bytes: the byte budget for this one call.
            deadline: the absolute caller deadline (from the reader's clock).

        Raises:
            LogRetrievalError: on a transport, permission or authentication
                failure that is not a plain absence.
        """
        if self._mode == "local":
            # A frozen snapshot caps at the size frozen at iteration start;
            # only a live cursor (following) heads the growing file.
            if self._frozen is not None and self._frozen.final_size is not None:
                size: int | None = self._frozen.final_size
            else:
                size = self._head(
                    self._final_key,
                    deadline,
                    self._location.final_uri or self._final_key,
                )
            if size is not None and self._offset < size and max_bytes > 0:
                end = min(self._offset + min(RANGE_CHUNK, max_bytes), size)
                try:
                    chunk = self._range(self._final_key, self._offset, end, deadline)
                except FileNotFoundError:
                    # The file vanished between head and read: end the
                    # bounded read here; a later refresh re-heads.
                    return b""
                self._offset += len(chunk)
                self.bytes_consumed += len(chunk)
                return chunk
            return b""

        if self._mode == "final":
            final_size = None
            if self._frozen is not None and self._frozen.final_size is not None:
                final_size = self._frozen.final_size
            else:
                final_size = self._head(
                    self._final_key,
                    deadline,
                    self._location.final_uri or self._final_key,
                )
            if final_size is not None and self._offset < final_size and max_bytes > 0:
                end = min(self._offset + min(RANGE_CHUNK, max_bytes), final_size)
                try:
                    chunk = self._range(self._final_key, self._offset, end, deadline)
                except FileNotFoundError:
                    return b""
                self._offset += len(chunk)
                self.bytes_consumed += len(chunk)
                return chunk
            return b""

        # Parts mode: every refresh starts with the final-object check.
        # A frozen cursor skips it: its bounds are fixed.
        if self._frozen is None:
            final_size = self._head(
                self._final_key, deadline, self._location.final_uri or self._final_key
            )
            if final_size is not None:
                self._mode = "final"
                self._offset = self._prefix_size + self._offset_in_part
                self.bytes_consumed = self._offset
                if self._offset < final_size and max_bytes > 0:
                    end = min(self._offset + min(RANGE_CHUNK, max_bytes), final_size)
                    chunk = self._range(self._final_key, self._offset, end, deadline)
                    self._offset += len(chunk)
                    self.bytes_consumed += len(chunk)
                    return chunk
                return b""

        # Continue the contiguous part run. At most one part per call.
        sizes = self._sizes_for_parts(deadline)
        while max_bytes > 0:
            if self._part not in sizes:
                larger = [p for p in sizes if p > self._part]
                if larger:
                    self.detail = f"missing part {self._part:06d}"
                # A gap is not an error: a later refresh picks the final
                # object up (or the missing part itself).
                return b""
            part_size = sizes[self._part]
            if self._offset_in_part >= part_size:
                self._prefix_size += part_size
                self._part += 1
                self._offset_in_part = 0
                continue
            end = min(self._offset_in_part + min(RANGE_CHUNK, max_bytes), part_size)
            key = self._part_key(self._part)
            try:
                chunk = self._range(key, self._offset_in_part, end, deadline)
            except FileNotFoundError:
                # Listed but missing: publication race. Do not advance; check
                # the final object immediately at the same offset. A frozen
                # cursor freezes the publish's size at the switch, so the
                # snapshot stays finite; a live cursor follows it onwards.
                final_size = self._head(
                    self._final_key,
                    deadline,
                    self._location.final_uri or self._final_key,
                )
                if final_size is not None:
                    if self._frozen is not None:
                        self._frozen = _FrozenBounds(final_size=final_size)
                    self._mode = "final"
                    self._offset = self._prefix_size + self._offset_in_part
                    self.bytes_consumed = self._offset
                    self.detail = None
                    if max_bytes > 0 and self._offset < final_size:
                        try:
                            chunk = self._range(
                                self._final_key,
                                self._offset,
                                min(
                                    self._offset + min(RANGE_CHUNK, max_bytes),
                                    final_size,
                                ),
                                deadline,
                            )
                        except FileNotFoundError:
                            return b""
                        self._offset += len(chunk)
                        self.bytes_consumed += len(chunk)
                        return chunk
                else:
                    self.detail = f"missing part {self._part:06d}"
                return b""
            self._offset_in_part += len(chunk)
            self.bytes_consumed += len(chunk)
            return chunk
        return b""

    def _sizes_for_parts(self, deadline: float) -> dict[int, int]:
        """The part sizes this cursor may read.

        A frozen cursor reads exactly the contiguous run it froze:
        ``max_part == 0`` is an empty frozen run, never a license to
        list live parts that appeared after the freeze. Only a live cursor
        lists the store.
        """
        if self._frozen is not None:
            return {
                p: s
                for p, s in self._frozen.parts.items()
                if p <= self._frozen.max_part
            }
        return self._list(deadline)

    # -- line assembly -----------------------------------------------------------

    def _feed(self, chunk: bytes) -> list[str]:
        """Decode ``chunk``, emitting every complete line. A trailing fragment
        stays buffered (with the incremental decoder state) for the next feed
        or for :meth:`finish`."""
        text = self._decoder.decode(chunk)
        parts = ("".join(self._line) + text).split("\n")
        self._line = [parts[-1]]
        return parts[:-1]

    def _in_flight(self) -> bool:
        """Whether a partial (unterminated) line is buffered."""
        return bool("".join(self._line))

    def poll(self, *, max_bytes: int = RANGE_CHUNK, deadline: float) -> list[str]:
        """Read forward up to ``max_bytes`` before ``deadline``, returning
        completed lines (without terminators).

        Streams by calling :meth:`read_raw` and assembling lines, so all
        transport semantics (final check, gaps, transitions, frozen bounds,
        cursor-advance rules) are shared with the raw copy.
        """
        raw = self.read_raw(max_bytes=min(max_bytes, RANGE_CHUNK), deadline=deadline)
        lines = self._feed(raw) if raw else []
        self.availability = (
            LogAvailability.STREAMING
            if self.bytes_consumed > 0
            else LogAvailability.WAITING
        )
        return lines

    def finish(self) -> list[str]:
        """Return the trailing (unterminated) fragment, once.

        The fragment is the one piece of text that is not a terminated line;
        it is emitted exactly once, when a snapshot ends or the stream is
        terminal, and never re-emitted.
        """
        if self._finished:
            return []
        self._finished = True
        tail = "".join(self._line)
        self._line = []
        return [tail] if tail else []


class RunLogReader:
    """Reads one :class:`RunLogLocation`: segmented cloud parts plus the
    final publish, or an appended-to local file, through the same cursor API.

    Bound externally (fixed per-attempt store timeouts, bounded chunk sizes,
    frozen snapshots) and internally (deadline-aware retries, capped drains,
    the constant-chunk tail scan). The clock and sleep are injected so tests
    never wait for real time; production uses ``time.monotonic`` / ``time.sleep``.

    Args:
        location: the resolved log location (native naming rules).
        store: an injectable obstore store (tests use MemoryStore); when
            ``None`` the dedicated bounded logs store is built through
            ``ResultStorage``, preserving credential conventions.
        clock: monotonic time source; defaults to ``time.monotonic``.
        sleep: sleeper; defaults to ``time.sleep``.

    Raises:
        LogsUnavailableError: if ``location`` is disabled (``no_log``) or has
            no recorded id (no URI to read).
    """

    def __init__(
        self,
        location: RunLogLocation,
        *,
        store: ObjectStore | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if location.disabled:
            raise LogsUnavailableError(
                LogAvailability.DISABLED, "logging is disabled for this step (no_log)"
            )
        if location.final_uri is None:
            raise LogsUnavailableError(
                LogAvailability.IDENTITY_UNAVAILABLE,
                "no run id was recorded for this step",
            )
        self._location = location
        self._clock = clock
        self._sleep = sleep
        self._final_key, self._parts_key = _store_keys(location)
        self._store = store if store is not None else _logs_store(location)

    # -- existence probe ----------------------------------------------------------

    @staticmethod
    def probe_exists(
        location: RunLogLocation,
        *,
        store: ObjectStore | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> bool:
        """Whether any log object already exists for ``location``.

        The pre-reservation existence check: a submission with an explicit
        run id is rejected when a final object or any part exists. Storage-only
        and therefore valid for disabled (``no_log``) locations too -- only the
        resolved URIs are consulted, never the ``disabled`` flag. Cloud:
        head the final object, then one bounded parts listing. Local: head the
        file. Bounded by ``REQUEST_BUDGET``; a transport or permission failure
        raises :class:`~empiroar.results.exceptions.LogRetrievalError`, and the
        budget alone raises the same (an unverifiable identity fails closed).

        Args:
            location: the resolved location whose URIs are probed.
            store: an injectable obstore store (tests use MemoryStore); when
                ``None`` the dedicated bounded logs store is built through
                :class:`~empiroar.results.filesystem.ResultStorage`.
            clock: monotonic time source; defaults to ``time.monotonic``.
            sleep: sleeper; defaults to ``time.sleep``.

        Returns:
            ``True`` when a final object or any recognized part exists.

        Raises:
            LogRetrievalError: on a transport/permission failure or when the
                attempt budget expires with no answer.
        """
        if location.final_uri is None:
            return False
        store = store if store is not None else _logs_store(location)
        final_key, parts_key = _store_keys(location)
        deadline = clock() + REQUEST_BUDGET
        try:
            head = _run_with_retries(
                lambda: store.head(final_key),
                deadline=deadline,
                uri=location.final_uri,
                clock=clock,
                sleep=sleep,
            )
        except FileNotFoundError:
            head = None
        except LogBudgetExpired:
            # The budget expired with no answer: an unverifiable identity must
            # fail closed rather than pass a probe that learned nothing.
            raise LogRetrievalError(location.final_uri, LogBudgetExpired()) from None
        if head is not None:
            return True
        if not location.is_cloud:
            return False
        try:
            listed = _run_with_retries(
                lambda: store.list(parts_key),
                deadline=deadline,
                uri=location.parts_prefix or parts_key,
                clock=clock,
                sleep=sleep,
            )
        except FileNotFoundError:
            return False
        except LogBudgetExpired:
            raise LogRetrievalError(location.final_uri, LogBudgetExpired()) from None
        any_part = False
        for chunk in listed:  # type: ignore[union-attr]
            entries = chunk if isinstance(chunk, list) else [chunk]
            for obj in entries:
                name = cast("str", cast("Any", obj)["path"]).rsplit("/", 1)[-1]
                if _PART_PATTERN.match(name):
                    any_part = True
                    break
            if any_part:
                break
        return any_part

    # -- retries ------------------------------------------------------------------

    def _with_retries(self, op: Callable[[], _T], *, deadline: float, uri: str) -> _T:
        """Run ``op`` with the deadline rule: start no attempt once less than
        ``MIN_ATTEMPT_WINDOW`` remains, cap each backoff at the time left, and
        keep the last cause.

        ``FileNotFoundError`` passes through as absence (no retry: absence is
        not transient). Every other error becomes a ``LogRetrievalError`` when
        the attempts or the budget run out with a cause; the budget alone (no
        failure) raises ``LogBudgetExpired``.
        """
        return _run_with_retries(
            op, deadline=deadline, uri=uri, clock=self._clock, sleep=self._sleep
        )

    # -- freeze and locate ----------------------------------------------------------

    def _freeze(self, deadline: float) -> _FrozenBounds:
        """Freeze the read bounds for one snapshot: the final size, or the
        highest contiguous part with its size, or the local file size."""
        if not self._location.is_cloud:
            size = self._head(
                self._final_key, deadline, self._location.final_uri or self._final_key
            )
            return _FrozenBounds(final_size=size if size is not None else 0)
        final_size = self._head(
            self._final_key, deadline, self._location.final_uri or self._final_key
        )
        if final_size is not None:
            return _FrozenBounds(final_size=final_size)
        sizes = self._list(deadline)
        contiguous = 1
        while contiguous in sizes:
            contiguous += 1
        max_part = contiguous - 1
        gap = contiguous if any(p > max_part for p in sizes) else None
        return _FrozenBounds(parts=sizes, max_part=max_part, gap=gap)

    def _head(self, key: str, deadline: float, uri: str) -> int | None:
        try:
            head = self._with_retries(
                lambda: self._store.head(key), deadline=deadline, uri=uri
            )
        except FileNotFoundError:
            return None
        return int(cast("Any", cast("dict[str, object]", head).get("size")))

    def _list(self, deadline: float) -> dict[int, int]:
        sizes: dict[int, int] = {}
        try:
            listed = self._with_retries(
                lambda: self._store.list(self._parts_key),
                deadline=deadline,
                uri=self._location.parts_prefix or self._parts_key,
            )
        except FileNotFoundError:
            return {}
        for chunk in listed:  # type: ignore[union-attr]
            entries = chunk if isinstance(chunk, list) else [chunk]
            for obj in entries:
                record = cast("Any", obj)
                name = cast("str", record["path"]).rsplit("/", 1)[-1]
                match = _PART_PATTERN.match(name)
                if match:
                    sizes[int(match.group(1))] = int(cast("Any", record.get("size")))
        return sizes

    def _range(self, key: str, start: int, end: int, deadline: float) -> bytes:
        if start >= end:
            return b""
        return bytes(
            self._with_retries(
                lambda: self._store.get_range(key, start=start, end=end),
                deadline=deadline,
                uri=key,
            )
        )

    def _live_cursor(self, frozen: _FrozenBounds | None = None) -> RunLogCursor:
        return RunLogCursor(self, None, frozen)

    def _at_frozen_end(self, cursor: RunLogCursor) -> bool:
        frozen = cursor._frozen
        if frozen is None:
            return False
        if frozen.final_size is not None and cursor._mode in ("final", "local"):
            return cursor._offset >= frozen.final_size
        if (
            frozen.max_part
            and cursor._mode == "parts"
            and cursor._part > frozen.max_part
        ):
            return True
        return False

    # -- locate-then-stream tail -----------------------------------------------------

    def _locate_tail_start(
        self, count: int, frozen: _FrozenBounds, deadline: float
    ) -> _CursorStart:
        """Phase 1 of ``tail=``: the start offset of the last ``count`` lines
        of the frozen content, found in fixed ``TAIL_SCAN_CHUNK`` chunks.

        Byte-level only: a 0x0A never appears inside a multibyte UTF-8
        sequence, so no decoding happens here and only the current chunk is
        held. Costs ``ceil(scanned / TAIL_SCAN_CHUNK)`` requests at most.
        """
        if frozen.final_size is not None:
            return self._scan_lines(
                final_size=(frozen.final_size or 0), count=count, deadline=deadline
            )
        part = frozen.max_part
        need = count
        while part >= 1:
            part_size = frozen.parts.get(part)
            if part_size is None:
                break
            running = part == frozen.max_part
            start, need = self._scan_part_lines(
                part, part_size, need, running, deadline
            )
            if start is not None:
                prefix = sum(size for p, size in frozen.parts.items() if p < part)
                return _CursorStart(part=part, offset_in_part=start, prefix_size=prefix)
            if need <= 0:
                break
            part -= 1
        # Fewer than `count` lines exist: start at the beginning.
        return _CursorStart(part=1, offset_in_part=0, prefix_size=0)

    def _scan_lines(
        self, *, final_size: int, count: int, deadline: float
    ) -> _CursorStart:
        """Reverse-scan the final/local object for the start of the last
        ``count`` lines, in fixed chunks."""
        pos = final_size
        need = count
        first = True
        while pos > 0:
            chunk_start = max(0, pos - TAIL_SCAN_CHUNK)
            chunk = self._range(self._final_key, chunk_start, pos, deadline)
            scan_end = len(chunk)
            if first and scan_end > 0 and chunk[-1] == 0x0A:
                # A trailing terminator does not count as a line.
                scan_end -= 1
            for i in range(scan_end - 1, -1, -1):
                if chunk[i] == 0x0A:
                    need -= 1
                    if need == 0:
                        return _CursorStart(offset=chunk_start + i + 1)
            if need <= 0:
                break
            pos = chunk_start
            first = False
        return _CursorStart(offset=0)

    def _scan_part_lines(
        self,
        part: int,
        part_size: int,
        count: int,
        newest: bool,
        deadline: float,
    ) -> tuple[int | None, int]:
        """Reverse-scan one part's frozen range for the qualifying newline.

        Returns ``(offset_in_part | None, remaining_count)``; ``None`` means
        the part ended before ``count`` lines were found and the caller
        continues with the next-lower part.
        """
        pos = part_size
        need = count
        first = True
        while pos > 0:
            chunk_start = max(0, pos - TAIL_SCAN_CHUNK)
            chunk = self._range(
                f"{self._parts_key}part-{part:06d}.log", chunk_start, pos, deadline
            )
            scan_end = len(chunk)
            if first and newest and scan_end > 0 and chunk[-1] == 0x0A:
                scan_end -= 1
            for i in range(scan_end - 1, -1, -1):
                if chunk[i] == 0x0A:
                    need -= 1
                    if need == 0:
                        return chunk_start + i + 1, 0
            pos = chunk_start
            first = False
            if pos == 0:
                break
        return None, need

    # -- public API -------------------------------------------------------------------

    def cursor(self, *, tail: int | None = None) -> RunLogCursor:
        """A fresh, independent read session.

        Args:
            tail: when set (a positive line count), the cursor is located to
                the start of the last ``tail`` lines of the content frozen at
                call time through a fixed-chunk reverse scan, then streams
                forward within those bounds. A following viewer explicitly
                calls ``resume_live()`` to release the end, preserving the
                located start and all byte/decoder state.

        Returns:
            The new :class:`RunLogCursor`; ``bytes_consumed`` starts after the
            skip when ``tail`` is set.
        """
        if tail is None:
            return self._live_cursor()
        deadline = self._clock() + REQUEST_BUDGET
        frozen = self._freeze(deadline)
        start = self._locate_tail_start(tail, frozen, deadline)
        cursor = RunLogCursor(self, start, frozen)
        return cursor

    def snapshot(self, *, tail: int | None = None) -> Iterator[str]:
        """Freeze the bounds and yield every line to that frozen end.

        Finite by construction: the freeze captures the final size, the
        highest contiguous part's size, or the local size at iteration start,
        and later writes are not read. The unterminated trailing fragment is
        emitted once, at the end. A retrieval failure raises; the deadline
        alone cuts the read short and yields the received prefix.

        Args:
            tail: optional line count; the snapshot then starts at the last
                ``tail`` lines of the frozen content.

        Raises:
            LogRetrievalError: on a transport/permission failure.
        """
        deadline = self._clock() + REQUEST_BUDGET
        frozen = self._freeze(deadline)
        cursor = self._live_cursor(frozen)
        if tail is not None:
            start = self._locate_tail_start(tail, frozen, deadline)
            cursor = RunLogCursor(self, start, frozen)
        try:
            while True:
                if self._at_frozen_end(cursor):
                    break
                if cursor.detail is not None:
                    break
                before = cursor.bytes_consumed
                lines = cursor.poll(max_bytes=RANGE_CHUNK, deadline=deadline)
                yield from lines
                if cursor.bytes_consumed == before and not lines:
                    # No progress with bounds pending (a vanished object or a
                    # stuck gap): the bounded snapshot ends with the received
                    # prefix.
                    break
        except LogBudgetExpired:
            # The budget alone cut the read short: the received prefix stands.
            cursor.availability = LogAvailability.INCOMPLETE
            cursor.detail = cursor.detail or "deadline expired before the end"
        yield from cursor.finish()

    def follow(
        self,
        *,
        is_terminal: Callable[[], bool],
        tail: int | None = None,
        timeout: float | None = None,
        poll_interval: float = 5.0,
    ) -> Iterator[str]:
        """Yield lines as they arrive until the step is terminal and drained.

        Args:
            is_terminal: queried every pass; once it returns ``True`` the
                stream drains to the end (bounded by ``DRAIN_BUDGET`` or the
                caller's remaining budget) and finishes with the trailing
                fragment. The drain never masks an execution outcome.
            tail: optional line count to start from (frozen locate phase; the
                viewer then releases the end and follows from that stable
                start without replaying history).
            timeout: optional wall-clock budget; on expiry ``TimeoutError``
                is raised after what was read is flushed. Execution is never
                cancelled.
            poll_interval: requested floor between refreshes; the transport's
                internal minimum (5 s cloud, 1 s local) still applies.

        Raises:
            TimeoutError: when the caller's budget expires.
            LogRetrievalError: on a transport/permission failure.
        """
        deadline = None if timeout is None else self._clock() + timeout
        interval = max(
            poll_interval,
            CLOUD_MIN_REFRESH if self._location.is_cloud else LOCAL_MIN_REFRESH,
        )
        cursor = self.cursor(tail=tail)
        cursor.resume_live()
        while True:
            poll_deadline = (
                deadline if deadline is not None else self._clock() + REQUEST_BUDGET
            )
            before = cursor.bytes_consumed
            try:
                lines = cursor.poll(max_bytes=RANGE_CHUNK, deadline=poll_deadline)
            except LogBudgetExpired:
                if deadline is not None:
                    raise TimeoutError("timed out following logs") from None
                lines = []
            progressed = cursor.bytes_consumed != before
            if lines or progressed:
                yield from lines
                if not is_terminal():
                    # Backlog catch-up: a poll that made progress means bytes
                    # are already known to be pending -- the refresh floor
                    # separates refreshes, not chunks of already-listed
                    # bytes, so keep reading without sleeping.
                    continue
                # Terminal: fall through to the bounded drain below.
            if is_terminal():
                drain_deadline = self._clock() + DRAIN_BUDGET
                if deadline is not None:
                    drain_deadline = min(drain_deadline, deadline)
                try:
                    while True:
                        remaining = drain_deadline - self._clock()
                        if remaining < MIN_ATTEMPT_WINDOW:
                            break
                        before = cursor.bytes_consumed
                        drained = cursor.poll(
                            max_bytes=RANGE_CHUNK, deadline=drain_deadline
                        )
                        if drained or cursor.bytes_consumed != before:
                            yield from drained
                            continue
                        # No progress: either drained to the end, a gap
                        # (parts-only), or nothing ever arrived.
                        break
                except LogBudgetExpired:
                    cursor.availability = LogAvailability.INCOMPLETE
                yield from cursor.finish()
                return
            # Refresh floor: at most one refresh per interval after an idle
            # poll (the transport minimum, 5 s cloud / 1 s local, is folded
            # into `interval`). Progress polls above are exempt, so a known
            # backlog drains at line speed; the post-terminal drain is also
            # exempt, so a terminal stream finishes without waiting.
            if deadline is not None:
                if self._clock() >= deadline:
                    raise TimeoutError("timed out following logs")
                nap = min(interval, deadline - self._clock())
                if nap >= MIN_ATTEMPT_WINDOW:
                    self._sleep(nap)
            else:
                self._sleep(interval)

    def status(
        self, *, step_terminal: bool, step_status: str | None = None
    ) -> LogStatus:
        """The step's current log state, from one bounded probe.

        Args:
            step_terminal: whether the step's durable status is terminal.
            step_status: the durable invocation status string, reported back
                untouched.

        Returns:
            The frozen :class:`LogStatus` value.
        """
        if self._location.disabled:
            return LogStatus(
                LogAvailability.DISABLED, self._location.final_uri, 0, step_status, None
            )
        if self._location.final_uri is None:
            return LogStatus(
                LogAvailability.IDENTITY_UNAVAILABLE, None, 0, step_status, None
            )
        deadline = self._clock() + REQUEST_BUDGET
        final_size = self._head(
            self._final_key, deadline, self._location.final_uri or self._final_key
        )
        sizes: dict[int, int] = {}
        if final_size is None and self._location.is_cloud:
            sizes = self._list(deadline)
        bytes_available = final_size if final_size is not None else sum(sizes.values())
        detail: str | None = None
        if step_terminal:
            if final_size is not None:
                availability = LogAvailability.COMPLETE
            elif sizes:
                availability = LogAvailability.PARTS_ONLY
                contiguous = 1
                while contiguous in sizes:
                    contiguous += 1
                if any(p > contiguous - 1 for p in sizes):
                    detail = f"missing part {contiguous:06d}"
            else:
                availability = LogAvailability.NOT_PRODUCED
        else:
            availability = (
                LogAvailability.STREAMING
                if bytes_available > 0
                else LogAvailability.WAITING
            )
        return LogStatus(
            availability, self._location.final_uri, bytes_available, step_status, detail
        )

    def copy_to(self, sink: BinaryIO, *, deadline: float | None = None) -> CopyResult:
        """Stream the current bytes to a binary sink, computing sha256 inline.

        Raw bytes are copied (never decoded text), in ``RANGE_CHUNK`` chunks,
        so peak memory is one chunk plus the hash state. The read bounds are
        frozen at the start, as a snapshot's are. A retrieval failure raises;
        the deadline alone cuts the copy short with ``INCOMPLETE``.

        Args:
            sink: a binary writable stream.
            deadline: absolute bound; defaults to ``now + REQUEST_BUDGET``.

        Returns:
            The :class:`CopyResult` (bytes, digest, availability, detail).

        Raises:
            LogRetrievalError: on a transport/permission failure.
        """
        if deadline is None:
            deadline = self._clock() + REQUEST_BUDGET
        digest = hashlib.sha256()
        total = 0
        frozen: _FrozenBounds | None = None
        cursor = self._live_cursor()
        try:
            frozen = self._freeze(deadline)
            cursor = self._live_cursor(frozen)
            while True:
                if self._at_frozen_end(cursor):
                    break
                raw = cursor.read_raw(max_bytes=RANGE_CHUNK, deadline=deadline)
                if not raw:
                    break
                sink.write(raw)
                digest.update(raw)
                total += len(raw)
        except LogBudgetExpired:
            # The budget alone (freeze included) cut the copy short: the
            # received prefix stands and the result reports INCOMPLETE.
            cursor.availability = LogAvailability.INCOMPLETE
        availability = cursor.availability
        if availability is LogAvailability.WAITING and total > 0:
            availability = LogAvailability.STREAMING
        if (
            availability is not LogAvailability.INCOMPLETE
            and frozen is not None
            and self._at_frozen_end(cursor)
            and frozen.final_size is not None
            and total == frozen.final_size
        ):
            availability = LogAvailability.COMPLETE
        return CopyResult(
            bytes=total,
            sha256=digest.hexdigest(),
            availability=availability,
            detail=cursor.detail
            or (
                frozen is not None
                and frozen.gap is not None
                and f"missing part {frozen.gap:06d}"
            )
            or None,
        )

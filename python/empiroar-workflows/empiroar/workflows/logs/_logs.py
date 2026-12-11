"""Private per-run-view log-reading capability.

:class:`RunLogAccess` is the one log-observation capability injected into
every :class:`~empiroar.workflows.runs.ToolRun` at its construction sites --
executor returns, session lookup, and dry runs alike -- so a submitted and a
reopened step expose the same reading surface with no execution handle,
Batch client, or job reattachment. It resolves each step's log identity
lazily from the persisted ``tool_config`` through the same closed decode
registry spec documents use and the native location resolver,
caches the outcome per view, and reads durable step status fresh from the
run context so following always observes newly terminal state. Like
``_completion`` and ``_cancellation`` in
:class:`~empiroar.workflows.runs.ToolRun`, it carries no write capability:
nothing here can mutate execution state, and the execution coordinator's
log I/O stays exactly zero.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from logging import Logger
from typing import TYPE_CHECKING, Any, TextIO, cast

from empiroar.results import (
    CLOUD_MIN_REFRESH,
    DRAIN_BUDGET,
    LOCAL_MIN_REFRESH,
    REQUEST_BUDGET,
    LogAvailability,
    LogBudgetExpired,
    LogRetrievalError,
    RunLogLocation,
    RunLogReader,
)

from empiroar.workflows.model import TERMINAL_INVOCATION_STATUSES

if TYPE_CHECKING:
    # Annotation-only: ``context.py`` imports the ``emit_*`` helpers below,
    # so a runtime import here would be a circular import.
    from empiroar.workflows.context import ToolRunContext

# Module-level clock and sleep seams, so the viewers (and their tests) can
# replace wall-clock waiting with deterministic fakes; production uses the
# plain ``time`` functions. The reader underneath keeps its own injected
# clock/sleep, driven by these at construction time.
_sleep = time.sleep
_monotonic = time.monotonic


def emit_info(
    logger: Logger,
    message: str,
    *args: object,
    extra: Mapping[str, object],
) -> None:
    """Emit one best-effort INFO record."""
    _emit(logger.info, message, *args, extra=extra)


def emit_warning(
    logger: Logger,
    message: str,
    *args: object,
    extra: Mapping[str, object],
) -> None:
    """Emit one best-effort WARNING record."""
    _emit(logger.warning, message, *args, extra=extra)


def emit_debug(
    logger: Logger,
    message: str,
    *args: object,
    extra: Mapping[str, object],
) -> None:
    """Emit one best-effort DEBUG record."""
    _emit(logger.debug, message, *args, extra=extra)


def _emit(
    log: Callable[..., None],
    message: str,
    *args: object,
    extra: Mapping[str, object],
) -> None:
    """Isolate logging faults without swallowing interrupts."""
    try:
        log(message, *args, extra=extra)
    except Exception:
        return


@dataclass(frozen=True, slots=True)
class _LogTarget:
    """One resolved per-step log target: a location, or an availability.

    Exactly one of ``location``/``availability`` is set. ``detail`` carries
    the decode/identity failure reason for availability outcomes.
    """

    location: RunLogLocation | None = None
    availability: LogAvailability | None = None
    detail: str | None = None


class RunLogAccess:
    """Private per-view log capability over one run context.

    Args:
        context: the run's read-only execution context; every observation
            reads through it freshly, and no state mutation path exists.
    """

    __slots__ = ("_context", "_targets")

    def __init__(self, context: ToolRunContext) -> None:
        self._context = context
        self._targets: dict[str, _LogTarget] = {}

    def target(self, step_key: str) -> _LogTarget:
        """The cached rich resolution for one step."""
        if step_key not in self._targets:
            self._targets[step_key] = self._resolve(step_key)
        return self._targets[step_key]

    def location(self, step_key: str) -> RunLogLocation | LogAvailability:
        """Resolve one step's log identity, lazily and cached per view.

        Args:
            step_key: the planned step identity.

        Returns:
            The resolved :class:`~empiroar.results.RunLogLocation`, or the
            blocking :class:`~empiroar.results.LogAvailability` (``DISABLED``
            for ``no_log`` steps, ``IDENTITY_UNAVAILABLE`` for legacy plans
            this package cannot give an identity to).
        """
        target = self.target(step_key)
        if target.availability is not None:
            return target.availability
        assert target.location is not None, "a resolved target carries a location"
        return target.location

    def detail(self, step_key: str) -> str | None:
        """Why ``location`` returned an availability (decode error text...).

        Args:
            step_key: the planned step identity (resolved if needed).
        """
        return self.target(step_key).detail

    def open_reader(
        self,
        location: RunLogLocation,
        *,
        clock: Callable[[], float] = _monotonic,
        sleep: Callable[[float], None] = _sleep,
    ) -> RunLogReader:
        """One shared-reader instance over a resolved location.

        The clock and sleep are injected -- the viewer seam mirroring the
        reader's own -- so console/viewer loops and their tests share one
        deterministic time source instead of waiting for wall-clock time.

        Args:
            location: the resolved location to read.
            clock: monotonic time source (seam for deterministic tests).
            sleep: sleeper (seam for deterministic tests).

        Returns:
            A fresh :class:`~empiroar.results.RunLogReader`; every call owns
            its own cursors, so two iterators never share read state.
        """
        return RunLogReader(location, clock=clock, sleep=sleep)

    def step_status(self, step_key: str) -> str:
        """One step's durable status string, read fresh from the context.

        Args:
            step_key: the planned step identity.

        Returns:
            The step's current invocation status value.

        Raises:
            KeyError: if ``step_key`` is not a planned step of the run.
        """
        for step in self._context.snapshot().steps:
            if step.step_key == step_key:
                return step.status.value
        raise KeyError(step_key)

    def is_step_terminal(self, step_key: str) -> bool:
        """Whether the step's fresh durable status is terminal.

        Args:
            step_key: the planned step identity.

        Returns:
            ``True`` once the freshly read status is one of the terminal
            invocation statuses; following drains and ends after this turns
            true.
        """
        for step in self._context.snapshot().steps:
            if step.step_key == step_key:
                return step.status in TERMINAL_INVOCATION_STATUSES
        raise KeyError(step_key)

    def _resolve(self, step_key: str) -> _LogTarget:
        """Decode the persisted config and classify one identity outcome.

        The decode registry import is local rather than module-top because
        ``tools.registry`` imports ``_POLL_INTERVAL_SECONDS`` from
        ``executors`` (its session default): a top-level import here would
        close an import cycle through ``executors`` -> ``_logs``. The lookup
        itself remains the one closed decode table spec documents use.

        Args:
            step_key: the planned step identity whose ``tool_config`` is read.

        Returns:
            The classified :class:`_LogTarget`: a location when
            the config carries an enabled ``run_id``; ``IDENTITY_UNAVAILABLE``
            (with the decode error as detail when reconstruction fails) for a
            legacy plan; ``DISABLED`` for ``no_log`` steps.
        """
        from empiroar.workflows.state import _thaw_json

        # The durable in-memory form deep-freezes nested mappings into
        # ``MappingProxyType``; the generated config constructors accept plain
        # dicts, so the thaw must recurse, not just unwrap the top level.
        tool_config = cast(
            "dict[str, Any]",
            _thaw_json(self._context.step(step_key).tool_config),
        )
        config: Any
        try:
            from empiroar.workflows.tools.registry import _decode_tool_binding

            binding = _decode_tool_binding(self._context.tool_name)
            config = binding.tool.config_type(**tool_config)
        except Exception as error:  # noqa: BLE001 - any decode failure is unavailability
            # Constructor rejection (unknown keyword, invalid value, ...) is a
            # "this package cannot reconstruct the step" outcome, not an error
            # that should break run inspection.
            return _LogTarget(
                availability=LogAvailability.IDENTITY_UNAVAILABLE,
                detail=f"cannot reconstruct the step config: {error}",
            )
        try:
            location = RunLogLocation.from_config(config)
        except ValueError as error:
            return _LogTarget(
                availability=LogAvailability.IDENTITY_UNAVAILABLE,
                detail=str(error),
            )
        if location.run_id is None:
            return _LogTarget(
                availability=LogAvailability.IDENTITY_UNAVAILABLE,
                detail="no run id was recorded for this step",
            )
        if location.disabled:
            return _LogTarget(availability=LogAvailability.DISABLED)
        return _LogTarget(location=location)


@dataclass(frozen=True, slots=True)
class ConsoleStep:
    """One step's inputs for the console log viewer.

    Built by :mod:`empiroar.workflows.runs`: the viewer needs the resolved
    location plus a fresh terminal check so ``_logs`` never reaches into a
    run view on its own.

    Attributes:
        step_key: the planned step identity (also the output prefix).
        location: the resolved log location.
        is_terminal: fresh durable terminal check for the step; a ``None``
            step is never treated as terminal (the caller's own terminal
            signal decides).
    """

    step_key: str
    location: RunLogLocation
    is_terminal: Callable[[], bool] | None = None
    store: Any | None = None


class _ConsoleCursor:
    """One step's console cursor and its error/exhaustion state.

    The reader and cursor are created lazily on the first poll (inside the
    caller's guarded ``poll_lines``), so a failing step's tail locate or
    reader construction surfaces as one retrieval notice
    instead of an exception escaping the viewer -- and a step whose log
    cannot be addressed never prevents its siblings from starting. A
    retrieval failure retires the step permanently (one notice,
    then the step stops; the execution outcome is never changed).
    """

    def __init__(
        self,
        step: ConsoleStep,
        *,
        tail: int | None,
        follow: bool,
        clock: Callable[[], float],
        sleep: Callable[[float], None],
    ) -> None:
        self.step = step
        self._tail = tail
        self._follow = follow
        self._clock = clock
        self._sleep = sleep
        self._cursor: Any | None = None
        self.retrieval_error: LogRetrievalError | None = None
        # Exhaustion is observed through cursor progress: a poll that moves
        # no bytes and produces no lines has drained everything the current
        # store view holds. It is re-checked on every progress, so a backlog
        # that arrives after an idle pass is still drained.
        self._last_consumed = -1
        self.exhausted = False

    def _ensure_cursor(self) -> Any:
        """The step's cursor, created on first use inside the guarded poll.

        Construction and the tail locate are I/O-bearing, so they run where
        :class:`LogRetrievalError` is handled (one notice, then the step
        retires). A FileNotFoundError during the tail locate means the frozen
        content moved to its published form between the listing and the scan;
        the retry falls back to an unlocated cursor, which follows the
        published object from its start rather than erroring or losing data.
        """
        if self.retrieval_error is not None:
            return None
        if self._cursor is None:
            uri = str(self.step.location.final_uri or self.step.location.logs_dir)
            try:
                reader = RunLogReader(
                    self.step.location,
                    store=self.step.store,
                    clock=self._clock,
                    sleep=self._sleep,
                )
                try:
                    self._cursor = reader.cursor(tail=self._tail)
                except FileNotFoundError:
                    self._cursor = reader.cursor(tail=None)
                if self._follow:
                    # Locate against frozen history, then explicitly opt into
                    # live observation. Snapshot viewers keep the same caps.
                    self._cursor.resume_live()
            except LogRetrievalError:
                raise
            except Exception as error:  # noqa: BLE001 - constructor failures surface as the one notice
                raise LogRetrievalError(uri, error) from error
        return self._cursor

    def poll_once(self, *, deadline: float) -> list[str]:
        """One bounded cursor poll; advances only on bytes read."""
        try:
            cursor = self._ensure_cursor()
            if cursor is None:
                return []
            lines = cursor.poll(max_bytes=1 << 20, deadline=deadline)
        except LogBudgetExpired:
            self.exhausted = True
            return []
        consumed = cursor.bytes_consumed
        progressed = bool(lines) or consumed != self._last_consumed
        if progressed:
            self.exhausted = False
        else:
            self.exhausted = True
        self._last_consumed = consumed
        return lines

    def finish(self) -> list[str]:
        """The once-only trailing (unterminated) fragment."""
        if self.retrieval_error is not None or self._cursor is None:
            return []
        return list(self._cursor.finish())


def _pass_interval(steps: Sequence[ConsoleStep], poll_interval: float) -> float:
    """The idle-pass refresh floor for one viewer.

    The configured ``poll_interval`` is a floor, and the transport minimum
    still applies: 5 s cloud, 1 s local. One interval per pass, taken from
    the slowest transport in the pool, so a mixed run respects every step's
    bound.
    """
    cloud = any(step.location.is_cloud for step in steps)
    return max(poll_interval, CLOUD_MIN_REFRESH if cloud else LOCAL_MIN_REFRESH)


def console_log_lines(
    steps: Sequence[ConsoleStep],
    *,
    terminal: Callable[[], bool],
    final_reason: Callable[[str | None], str],
    tail: int | None = None,
    follow: bool = False,
    timeout: float | None = None,
    poll_interval: float = 5.0,
    file: TextIO | None = None,
    clock: Callable[[], float] = _monotonic,
    sleep: Callable[[float], None] = _sleep,
) -> Iterator[tuple[str | None, list[str]]]:
    """Fair round-robin console lines for one run.

    One generator object serves every consumer; the pull protocol is: the
    caller fetches with ``next(stream)`` once per pass, and each pass reads
    at most one bounded chunk per step, in plan order, so a busy step can
    never starve a quiet one. Yield items are ``(step_key, lines)`` with
    lines step-prefixed; an idle pass yields ``("", [])``. The generator
    owns pacing: while following, an idle pass sleeps the refresh floor
    (``max(poll_interval, 5 s cloud / 1 s local)``) through the injected
    ``sleep`` before the next pass, so callers must forward their clock and
    sleep seams. A pass that made progress does not sleep, so a known
    backlog drains at line speed.

    When the run-level ``terminal`` signal turns true, every alive step is
    drained fairly -- round after round until a full round makes no
    progress, bounded by ``DRAIN_BUDGET`` (capped by the caller's timeout) --
    and each step's unterminated fragment is emitted exactly once when the
    step retires. A retrieval failure prints
    ``[step] log retrieval failed: ...`` once and retires that step. A final
    ``(None, [report_line])`` item ends the stream.

    Args:
        steps: the steps, in plan order.
        terminal: fresh stop signal; when true the remaining content is
            drained then the report line ends the stream.
        final_reason: builds the final report line.
        tail: optional per-step last-N history shown before following.
        follow: when false, one snapshot per step is read and a step that
            makes no progress drops out (the stream then ends).
        timeout: optional wall-clock deadline; on expiry ``TimeoutError`` is
            raised after everything flushed.
        poll_interval: requested refresh floor between log refreshes.
        file: output stream (default ``sys.stdout``).
        clock: monotonic source; defaults to this module's seam.
        sleep: sleeper; defaults to this module's seam.
    """
    if file is None:
        import sys

        file = sys.stdout
    deadline = None if timeout is None else clock() + timeout
    alive: dict[str, _ConsoleCursor] = {
        step.step_key: _ConsoleCursor(
            step, tail=tail, follow=follow, clock=clock, sleep=sleep
        )
        for step in steps
    }
    order = [step.step_key for step in steps]
    failures: set[str] = set()
    last_key: str | None = None
    interval = _pass_interval(steps, poll_interval)

    def poll_lines(key: str, source: _ConsoleCursor) -> list[str]:
        nonlocal last_key
        if source.retrieval_error is not None:
            return []
        try:
            # Each read gets its own bounded attempt budget; the viewer's
            # timeout is enforced by the outer polling loops, never by
            # shrinking a read below its minimum window -- doing so would
            # turn a tight viewer deadline into an instant, empty read.
            return source.poll_once(deadline=clock() + REQUEST_BUDGET)
        except LogRetrievalError as error:
            if key not in failures:
                failures.add(key)
                print(
                    f"[{key}] log retrieval failed: {error}",
                    file=file,
                    flush=True,
                )
            source.retrieval_error = error
            return []

    def emit(key: str, lines: list[str]) -> tuple[str, list[str]]:
        nonlocal last_key
        last_key = key
        return key, [f"[{key}] {line}" for line in lines]

    try:
        while True:
            # A step that failed retrieval leaves the pool before its next
            # round, so the loop can end when nothing remains.
            for key, source in list(alive.items()):
                if source.retrieval_error is not None:
                    del alive[key]
            # The run-level stop signal is evaluated once per pass, before
            # the step loop, so per-step state (and any caller-side shared
            # durable read it triggers) is fresh for the whole pass.
            if terminal() is True:
                # Fair bounded drain: poll every alive step round after round
                # until one full round makes no progress, bounded by
                # DRAIN_BUDGET (capped by the caller's remaining timeout).
                # The drain is exempt from the refresh floor: these are the
                # last known bytes of terminal steps.
                drain_deadline = clock() + DRAIN_BUDGET
                if deadline is not None:
                    drain_deadline = min(drain_deadline, deadline)
                while alive:
                    for key, source in list(alive.items()):
                        if source.retrieval_error is not None:
                            del alive[key]
                    if not alive:
                        break
                    made_progress = False
                    for key in order:
                        source = alive.get(key)
                        if source is None:
                            continue
                        if clock() >= drain_deadline:
                            break
                        lines = poll_lines(key, source)
                        if not source.exhausted and source.retrieval_error is None:
                            made_progress = True
                        if lines:
                            made_progress = True
                            yield emit(key, lines)
                    if not made_progress or clock() >= drain_deadline:
                        break
                # Retire every remaining step, emitting its fragment once.
                for key in order:
                    source = alive.pop(key, None)
                    if source is None:
                        continue
                    for fragment in source.finish():
                        yield emit(key, [fragment])
                break
            progressed = False
            for key in order:
                source = alive.get(key)
                if source is None:
                    continue
                step = source.step
                lines = poll_lines(key, source)
                if not source.exhausted and source.retrieval_error is None:
                    progressed = True
                if lines:
                    progressed = True
                    yield emit(key, lines)
                if step.is_terminal is not None and step.is_terminal():
                    # A terminal step keeps its turn until a poll makes no
                    # progress; retirement always emits the trailing
                    # fragment, so an unterminated last line survives.
                    if source.retrieval_error is not None or source.exhausted:
                        del alive[key]
                        for fragment in source.finish():
                            yield emit(key, [fragment])
                elif not follow and source.exhausted:
                    del alive[key]
                    for fragment in source.finish():
                        yield emit(key, [fragment])
            if not alive:
                break
            if deadline is not None and clock() >= deadline:
                raise TimeoutError("timed out viewing logs")
            # Idle-pass pacing: one nap per pass through the caller's sleep
            # seam. A pass that made progress does not sleep (backlog
            # catch-up), and snapshots (follow=False) never sleep.
            if follow and not progressed:
                nap = interval
                if deadline is not None:
                    nap = min(nap, max(deadline - clock(), 0.0))
                if nap > 0:
                    sleep(nap)
            yield "", []
    except KeyboardInterrupt:
        print("interrupted; execution continues", file=file, flush=True)
        raise
    yield None, [final_reason(last_key)]

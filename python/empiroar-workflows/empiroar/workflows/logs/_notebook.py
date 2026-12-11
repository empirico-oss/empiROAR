"""Notebook ``display_logs`` rendering, with soft IPython import.

The notebook viewer is one bounded, blocking, single display: lines
accumulate into a fixed ``max_lines`` buffer, one ``<pre>`` block renders
under a per-step header inside a scrollable ``<div>``, and the display is
created once (``display(..., display_id=True)``) then updated in place at
most once per second plus one final update. Header probes respect each
transport's refresh floor, with one fresh final probe so the final update
records the true reason viewing stopped
(complete, parts only, retrieval error, timed out, interrupted) and never
renders status text as a log line. When IPython is not importable the
viewer degrades honestly: one stderr note and the console ``print_logs``
path with the same arguments. Nothing persists after return; running the
cell again creates a new display and a new reader.
"""

from __future__ import annotations

import html
import sys
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, TextIO

from empiroar.results import (
    CLOUD_MIN_REFRESH,
    LOCAL_MIN_REFRESH,
    LogAvailability,
)

if TYPE_CHECKING:
    from empiroar.workflows.runs import StepRun

# Module seams for throttling; tests replace them so no update waits on a
# real clock.
_sleep = time.sleep
_monotonic = time.monotonic

_BLOCKING_REASONS = {
    "complete": "complete",
    "parts_only": "parts only",
    "timed_out": "timed out (execution continues)",
    "interrupted": "interrupted (execution continues)",
    "retrieval_error": "retrieval error",
}


def _escape(text: str) -> str:
    """HTML-escape one rendered line."""
    return html.escape(text, quote=False)


def render_display(
    headers: Sequence[tuple[str, str, str, int, str | None]],
    lines: Sequence[str],
    *,
    dropped: int,
    reason: str,
) -> str:
    """The single display HTML: per-step headers, buffer, final reason.

    Args:
        headers: one ``(step_key, step_status, availability, bytes_read,
            uri)`` per followed step, as already formatted strings.
        lines: the buffered (already step-prefixed) lines to render.
        dropped: how many older lines fell out of the bounded buffer.
        reason: the final-reason key (one of ``_BLOCKING_REASONS``).

    Returns:
        The HTML string handed to ``HTML(...)`` for ``display``/``update``.
    """
    parts = ['<div style="max-height: 24em; overflow-y: auto">']
    for key, step_status, availability, bytes_read, uri in headers:
        parts.append(
            f"<strong>{_escape(key)}</strong> [{_escape(step_status)}] "
            f"{_escape(availability)} {bytes_read} bytes"
        )
        if uri:
            parts.append(f" &mdash; {_escape(uri)}")
        parts.append("<br/>")
    parts.append("<pre>")
    if dropped:
        parts.append(f"<em>{dropped} lines dropped</em>\n")
    parts.append("\n".join(_escape(line) for line in lines))
    parts.append("</pre>")
    reason_text = _BLOCKING_REASONS.get(reason, reason)
    parts.append(f"<em>view stopped: {reason_text}</em>")
    parts.append("</div>")
    return "\n".join(parts)


def _ipython_display() -> Any | None:
    """Lazily resolve the soft IPython display surface, or ``None``.

    ``sys.modules`` is consulted first so a test (or an embedding shell)
    that already published its display surface can bypass the real import.
    """
    existing = sys.modules.get("IPython.display")
    if existing is not None:
        return existing
    try:
        import IPython.display  # noqa: PLC0415 - soft import by design

        return IPython.display
    except Exception:  # noqa: BLE001 - any import problem degrades to console
        return None


def display_logs(  # noqa: PLR0912, PLR0915 - one coherent notebook loop
    step_views: Any,
    tail: int | None = 200,
    follow: bool = False,
    timeout: float | None = None,
    poll_interval: float = 5.0,
    max_lines: int = 1000,
    file: TextIO | None = None,
    skip_unavailable: bool = False,
) -> None:
    """Render one live log display; delegates to ``print_logs`` without IPython.

    Args:
        step_views: the :class:`~empiroar.workflows.runs.StepRun` views to
            watch (one step or many; the caller passes the run's steps).
        tail: initial per-step history; ``None`` reads everything.
        follow: keep blocking until every step is terminal and drained.
        timeout: optional wall-clock budget (following only).
        poll_interval: requested refresh floor.
        max_lines: the bounded buffer size across all steps (default 1000).
        file: the console fallback's output stream.
        skip_unavailable: run-level policy; retain unavailable headers and
            skip their reads. Explicit single-step reads still raise.
    """
    if not isinstance(max_lines, int) or max_lines <= 0:
        raise ValueError("max_lines must be a positive integer")
    if file is None:
        file = sys.stdout

    from empiroar.workflows.logs._logs import ConsoleStep, console_log_lines

    views: Sequence[StepRun] = tuple(step_views)
    views_by_key = {step.step_key: step for step in views}
    if skip_unavailable:
        from empiroar.workflows.runs import _resolvable_console_steps

        steps = _resolvable_console_steps(
            views, file, lambda key: views_by_key[key]._is_step_terminal()
        )
    else:
        steps = [
            ConsoleStep(
                step_key=step.step_key,
                location=step._require_log_location(),
                is_terminal=step._is_step_terminal,
            )
            for step in views
        ]

    def terminal() -> bool:
        if not follow:
            return False
        return all(step._is_step_terminal() for step in views)

    stream = console_log_lines(
        steps,
        terminal=terminal,
        # The display renders its own reason from the steps' end state; this
        # placeholder keeps the stream's final item from being shown as a
        # log line (the loop skips ``key is None`` items below).
        final_reason=lambda _last: "stop reason",
        tail=tail,
        follow=follow,
        timeout=timeout,
        poll_interval=poll_interval,
        file=file,
        # The generator owns the idle-pass nap; forward this module's seams
        # so tests (and embedders) stay deterministic.
        clock=_monotonic,
        sleep=_sleep,
    )

    def stop_reason(rows: Sequence[tuple[str, str, str, int, str | None]]) -> str:
        """Derive the stop reason from the final header observation.

        A probe failure is itself the reason (retrieval error); a terminal
        step whose log never published its final object reports ``parts
        only``. This replaces guessing from the stream, whose own report
        line is console formatting.
        """
        for _key, _status, availability, _bytes, _uri in rows:
            if availability == "retrieval_error":
                return "retrieval_error"
            if availability == LogAvailability.PARTS_ONLY.value:
                return "parts_only"
        return "complete"

    header_cache: dict[str, tuple[float, tuple[str, str, str, int, str | None]]] = {}
    refresh_floors = {
        step.step_key: CLOUD_MIN_REFRESH
        if step.location.is_cloud
        else LOCAL_MIN_REFRESH
        for step in steps
    }

    def headers(*, force: bool = False) -> list[tuple[str, str, str, int, str | None]]:
        """Reuse status within the transport floor; force one final observation.

        Rendering may be faster than cloud observation (one versus five
        seconds). Cache both status and errors so a large backlog does not
        amplify network probes. Final rendering bypasses the cache because
        terminal state and stop reason must reflect the same observation.
        """
        rows: list[tuple[str, str, str, int, str | None]] = []
        for step in views:
            now = _monotonic()
            cached = header_cache.get(step.step_key)
            if (
                not force
                and cached is not None
                and now - cached[0]
                < refresh_floors.get(step.step_key, LOCAL_MIN_REFRESH)
            ):
                rows.append(cached[1])
                continue
            try:
                status = step.get_log_status()
            except Exception:  # noqa: BLE001 - report, never raise, per step
                row = (step.step_key, "unknown", "retrieval_error", 0, None)
            else:
                row = (
                    step.step_key,
                    status.step_status or "unknown",
                    status.availability.value,
                    status.bytes_available,
                    status.uri,
                )
            header_cache[step.step_key] = (now, row)
            rows.append(row)
        return rows

    display_module = _ipython_display()
    if display_module is None:
        print(
            "empiroar: IPython display is not available; falling back to "
            "console print_logs",
            file=sys.stderr,
            flush=True,
        )
        for key, lines in stream:
            if key is None:
                continue
            for line in lines:
                print(line, file=file, flush=True)
        return

    handle: Any = None
    buffer: list[str] = []
    dropped = 0
    last_update = _monotonic()
    reason = "complete"

    def refresh(*, final: bool = False) -> None:
        nonlocal handle, reason
        rows = headers(force=final)
        if final and reason == "complete":
            reason = stop_reason(rows)
        rendered = render_display(rows, buffer, dropped=dropped, reason=reason)
        html_obj = display_module.HTML(rendered)
        if handle is None:
            handle = display_module.display(html_obj, display_id=True)
        else:
            handle.update(html_obj)

    refresh()
    try:
        for key, lines in stream:
            if key is None:
                # The stream's final item is its console report line, never
                # a log line; the display renders the stop reason itself.
                continue
            for line in lines:
                if not line:
                    continue
                buffer.append(line)
                if len(buffer) > max_lines:
                    overflow = len(buffer) - max_lines
                    del buffer[:overflow]
                    dropped += overflow
            now = _monotonic()
            if now - last_update >= 1.0:
                last_update = now
                refresh()
            # Idle-pass pacing is the generator's job (it sleeps the refresh
            # floor through the seams forwarded above).
    except KeyboardInterrupt:
        reason = "interrupted"
        refresh(final=True)
        raise
    except TimeoutError:
        reason = "timed_out"
        refresh(final=True)
        raise
    refresh(final=True)

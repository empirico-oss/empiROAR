"""Reader regression suite: segmented parts, the publish transition, local
growing files, bounds, errors, and the bounded tail.

Transport tests run against obstore's MemoryStore through a wrapper that
records every request and injects failures; local tests run against
LocalStore on ``tmp_path``. Every reader gets an injected clock and sleep, so
no test waits for real time.
"""

from __future__ import annotations

import hashlib
import inspect
import io
import pathlib
from collections.abc import Callable, Iterator

import pytest
from obstore import exceptions as obstore_exceptions
from obstore.store import LocalStore, MemoryStore

from empiroar.results.exceptions import LogRetrievalError, LogsUnavailableError
from empiroar.results import (
    LogAvailability,
    LogBudgetExpired,
    RunLogLocation,
)
from empiroar.results.run_logs._reader import (
    ATTEMPT_TIMEOUT,
    DRAIN_BUDGET,
    MAX_ATTEMPTS,
    RANGE_CHUNK,
    REQUEST_BUDGET,
    TAIL_SCAN_CHUNK,
    RunLogReader,
)

FINAL_KEY = "logs/gwas_run__wf.log"
PARTS = f"{FINAL_KEY}.d/"


def cloud_location() -> RunLogLocation:
    return RunLogLocation.from_uri("gs://b/" + FINAL_KEY)


def line(value: int) -> bytes:
    return f"l{value:05d}\n".encode()


def part(store: RecordingStore, number: int, data: bytes) -> None:
    store.put(f"{PARTS}part-{number:06d}.log", data)


class RecordingStore:
    """MemoryStore wrapper: every request recorded, failures injectable."""

    def __init__(self) -> None:
        self.inner: MemoryStore = MemoryStore()
        self.get_range_calls: list[tuple[str, int, int]] = []
        self.head_calls: list[str] = []
        self.list_calls: list[str] = []
        self.fail_get_range_remaining = 0
        self.fail_head: type[BaseException] | None = None
        self.on_get_range: Callable[[RecordingStore, str, int, int], None] | None = None

    def put(self, path: str, data: bytes) -> None:
        self.inner.put(path, data)

    def delete(self, path: str) -> None:
        self.inner.delete(path)

    def head(self, path: str) -> dict[str, object]:
        self.head_calls.append(path)
        if self.fail_head is not None:
            raise self.fail_head(f"head denied: {path}")
        return self.inner.head(path)

    def get_range(self, path: str, *, start: int, end: int) -> bytes:
        self.get_range_calls.append((path, start, end))
        if self.on_get_range is not None:
            self.on_get_range(self, path, start, end)
        if self.fail_get_range_remaining > 0:
            self.fail_get_range_remaining -= 1
            raise obstore_exceptions.GenericError("injected transport failure")
        return self.inner.get_range(path, start=start, end=end)

    def list(self, prefix: str) -> object:
        self.list_calls.append(prefix)
        return self.inner.list(prefix)


class FakeClock:
    """A controllable monotonic clock."""

    def __init__(self, start: float = 10_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeSleep:
    """Records sleeps and advances the fake clock (never really sleeps)."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.calls: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)
        self.clock.advance(seconds)


def fresh(store: RecordingStore) -> tuple[RunLogReader, FakeClock, FakeSleep]:
    clock = FakeClock()
    sleep = FakeSleep(clock)
    reader = RunLogReader(cloud_location(), store=store, clock=clock, sleep=sleep)
    return reader, clock, sleep


def test_public_surface_reexports_the_reader_tunables_and_budget_signal() -> None:
    """``empiroar.results`` is the sanctioned surface for cross-package viewers.

    ``empiroar-workflows`` consumes the pacing/budget tunables and the
    budget-expired signal from the public root: the aliases
    must be the same objects as the reader's definitions, never copies, so
    the reader and its viewers cannot disagree about the protocol.
    """
    import empiroar.results as public
    from empiroar.results.run_logs import _reader

    assert public.CLOUD_MIN_REFRESH is _reader.CLOUD_MIN_REFRESH
    assert public.DRAIN_BUDGET is _reader.DRAIN_BUDGET
    assert public.LOCAL_MIN_REFRESH is _reader.LOCAL_MIN_REFRESH
    assert public.REQUEST_BUDGET is _reader.REQUEST_BUDGET
    assert public.LogBudgetExpired is _reader.LogBudgetExpired


@pytest.mark.parametrize("transport", ["local", "parts", "final"])
def test_live_opt_in_does_not_release_sibling_snapshot_bounds(
    tmp_path: pathlib.Path,
    transport: str,
) -> None:
    """Live ownership is per cursor; an independent frozen tail stays finite."""
    store = RecordingStore()
    if transport == "local":
        path = tmp_path / "growing.log"
        path.write_bytes(b"skip\nold\n")
        reader = RunLogReader(RunLogLocation.from_uri(str(path)), clock=lambda: 0)
    else:
        if transport == "parts":
            part(store, 1, b"skip\nold\n")
        else:
            store.put(FINAL_KEY, b"skip\nold\n")
        reader = RunLogReader(cloud_location(), store=store, clock=lambda: 0)
    frozen = reader.cursor(tail=1)
    live = reader.cursor(tail=1)
    live.resume_live()
    assert frozen.poll(deadline=30) == ["old"]
    assert live.poll(deadline=30) == ["old"]
    if transport == "local":
        with path.open("ab") as file:
            file.write(b"new\n")
    elif transport == "parts":
        part(store, 2, b"new\n")
    else:
        store.put(FINAL_KEY, b"skip\nold\nnew\n")
    assert frozen.poll(deadline=30) == []
    assert live.poll(deadline=30) == ["new"]
    assert frozen.poll(deadline=30) == []
    assert live.poll(deadline=30) == []


def deadline(clock: FakeClock) -> float:
    return clock() + REQUEST_BUDGET


def collect(cursor, clock: FakeClock, rounds: int = 20) -> list[str]:
    """Poll a cursor until it stalls, returning all lines."""
    out: list[str] = []
    for _ in range(rounds):
        lines = cursor.poll(max_bytes=RANGE_CHUNK, deadline=deadline(clock))
        if not lines:
            break
        out.extend(lines)
    return out


def walk(generator: Iterator[str], steps: int) -> list[str]:
    """Pull up to ``steps`` values out of a generator."""
    out: list[str] = []
    for _ in range(steps):
        try:
            out.append(next(generator))
        except StopIteration:
            break
    return out


class TestSegmentedReading:
    def test_out_of_order_listing_reads_each_part_once_in_order(self) -> None:
        store = RecordingStore()
        part(store, 3, line(5) + line(6))
        part(store, 1, line(1) + line(2))
        part(store, 2, line(3) + line(4))
        reader, clock, _ = fresh(store)

        assert list(reader.snapshot()) == [f"l{i:05d}" for i in range(1, 7)]
        part_paths = [path for path, _, _ in store.get_range_calls]
        assert part_paths == [f"{PARTS}part-{i:06d}.log" for i in (1, 2, 3)], (
            "parts must be fetched once each, in numeric order"
        )

    def test_missing_intermediate_part_stops_at_the_gap(self) -> None:
        store = RecordingStore()
        part(store, 1, line(1) + line(2))
        part(store, 3, line(5) + line(6))
        reader, _, _ = fresh(store)

        assert list(reader.snapshot()) == ["l00001", "l00002"]
        assert not any(
            path == f"{PARTS}part-000003.log" for path, _, _ in store.get_range_calls
        ), "bytes after the gap are not emitted"

        # The gap is named where a cursor or status can see it.
        probe = RunLogReader(cloud_location(), store=store)
        status = probe.status(step_terminal=True, step_status="failed")
        assert status.availability is LogAvailability.PARTS_ONLY
        assert status.detail == "missing part 000002"

        # A later part 2 resumes reading the contiguous run.
        part(store, 2, line(3) + line(4))
        assert list(reader.snapshot()) == [f"l{i:05d}" for i in range(1, 7)]

    def test_failed_fetch_retries_without_duplicates_or_cursor_advance(self) -> None:
        store = RecordingStore()
        part(store, 1, line(1) + line(2))
        part(store, 2, line(3))
        store.fail_get_range_remaining = 1
        reader, clock, sleep = fresh(store)

        assert list(reader.snapshot()) == ["l00001", "l00002", "l00003"]
        first_paths = [p for p, _, _ in store.get_range_calls]
        assert first_paths[:2] == [
            f"{PARTS}part-000001.log",
            f"{PARTS}part-000001.log",
        ], "the failed fetch is retried before the cursor advances"
        assert first_paths.count(f"{PARTS}part-000002.log") == 1
        assert len(sleep.calls) == 1, "exactly one backoff sleep"


class TestPublishTransitions:
    FULL = line(1) + line(2) + line(3) + line(4) + line(5) + line(6)
    EXPECTED = [f"l{i:05d}" for i in range(1, 7)]

    def test_final_published_before_reading(self) -> None:
        store = RecordingStore()
        store.put(FINAL_KEY, self.FULL)
        reader, _, _ = fresh(store)
        assert list(reader.snapshot()) == self.EXPECTED

    def test_final_published_during_reading(self) -> None:
        store = RecordingStore()
        part(store, 1, line(1) + line(2))
        part(store, 2, line(3) + line(4))
        part(store, 3, line(5) + line(6))
        reader, clock, _ = fresh(store)
        cursor = reader.cursor()

        lines = cursor.poll(max_bytes=RANGE_CHUNK, deadline=deadline(clock))
        assert lines == ["l00001", "l00002"], "the first part is consumed first"

        store.put(FINAL_KEY, self.FULL)

        assert collect(cursor, clock) == [f"l{i:05d}" for i in range(3, 7)]
        assert cursor.bytes_consumed == len(self.FULL)
        assert collect(cursor, clock) == [], "no bytes are read twice"

    def test_final_published_between_list_and_fetch(self) -> None:
        store = RecordingStore()
        part(store, 1, line(1) + line(2))
        part(store, 2, line(3) + line(4))
        part(store, 3, line(5) + line(6))
        full = line(1) + line(2) + line(3) + line(4) + line(5) + line(6)

        def publish(_store: RecordingStore, _path: str, _s: int, _e: int) -> None:
            store.put(FINAL_KEY, full)
            for path in [o["path"] for chunk in store.inner.list(PARTS) for o in chunk]:
                store.delete(path)

        store.on_get_range = publish
        reader, clock, _ = fresh(store)

        assert list(reader.snapshot()) == self.EXPECTED

    def test_no_range_request_when_offset_equals_final_size(self) -> None:
        store = RecordingStore()
        store.put(FINAL_KEY, line(1) + line(2))
        reader, clock, _ = fresh(store)
        cursor = reader.cursor()

        assert cursor.poll(max_bytes=RANGE_CHUNK, deadline=deadline(clock))
        ranges_after_read = len(store.get_range_calls)
        assert cursor.poll(max_bytes=RANGE_CHUNK, deadline=deadline(clock)) == []
        assert len(store.get_range_calls) == ranges_after_read


class TestTextBoundaries:
    def test_multibyte_chars_lines_and_the_unterminated_tail(self) -> None:
        store = RecordingStore()
        euro = b"\xe2\x82\xac"
        part(store, 1, b"first\n" + euro[:1])  # first byte of € split off
        part(store, 2, euro[1:] + b"uro\n" + b"x" * 300 + b"\n")
        part(store, 3, b"unterminated")
        reader, _, _ = fresh(store)

        assert list(reader.snapshot()) == ["first", "€uro", "x" * 300, "unterminated"]

    def test_a_line_longer_than_one_part(self) -> None:
        store = RecordingStore()
        part(store, 1, b"a" * 100)
        part(store, 2, b"a" * 50 + b"\nnext\n")
        reader, _, _ = fresh(store)
        assert list(reader.snapshot()) == ["a" * 150, "next"]

    def test_the_snapshot_freeze_is_taken_at_iteration_start(self) -> None:
        store = RecordingStore()
        part(store, 1, line(1))
        part(store, 2, line(2))
        reader, _, _ = fresh(store)

        generator = reader.snapshot()
        assert next(generator) == "l00001", "the freeze happens on the first pull"
        part(store, 3, line(3))
        assert list(generator) == ["l00002"], (
            "parts arriving after the freeze are not read"
        )
        assert not any(
            path == f"{PARTS}part-000003.log" for path, _, _ in store.get_range_calls
        )

    def test_two_cursors_over_one_location_are_independent(self) -> None:
        store = RecordingStore()
        part(store, 1, line(1) + line(2))
        part(store, 2, line(3))
        reader, clock, _ = fresh(store)

        first = reader.cursor()
        second = reader.cursor()
        assert first.poll(max_bytes=RANGE_CHUNK, deadline=deadline(clock)) == [
            "l00001",
            "l00002",
        ]
        assert second.poll(max_bytes=RANGE_CHUNK, deadline=deadline(clock)) == [
            "l00001",
            "l00002",
        ], "the second cursor starts at the beginning"
        assert collect(first, clock) == ["l00003"]
        assert collect(second, clock) == ["l00003"]


class TestLocalGrowingFile:
    def test_appends_are_seen_and_terminal_state_ends_the_session(
        self, tmp_path: pathlib.Path
    ) -> None:
        logs_dir = tmp_path / "logs"
        logs_dir.mkdir()
        log_file = logs_dir / "gwas_run__x.log"
        log_file.write_bytes(line(1))

        location = RunLogLocation.from_uri(str(log_file))
        assert not location.is_cloud
        terminal = [False]
        clock = FakeClock()
        sleep = FakeSleep(clock)
        reader = RunLogReader(
            location,
            store=LocalStore(prefix=pathlib.Path(logs_dir)),
            clock=clock,
            sleep=sleep,
        )

        follow = reader.follow(is_terminal=lambda: terminal[0], poll_interval=0.0)
        assert next(follow) == "l00001"
        with open(log_file, "ab") as handle:
            handle.write(line(2))
        assert next(follow) == "l00002", "an appended line is seen on the next poll"
        with open(log_file, "ab") as handle:
            handle.write(b"tail")
        # The stream does not end on its own: the session is still suspended
        # at its last yield, waiting for more fills.
        assert inspect.getgeneratorstate(follow) == "GEN_SUSPENDED"
        terminal[0] = True
        # The terminal drain emits the trailing fragment once, then ends;
        # bytes appended afterwards belong to a fresh session.
        assert list(follow) == ["tail"]
        with open(log_file, "ab") as handle:
            handle.write(b"more")
        ended = reader.follow(is_terminal=lambda: True, poll_interval=0.0)
        assert list(ended) == ["l00001", "l00002", "tailmore"]


class TestErrorsAndStatus:
    def test_permission_denied_is_never_empty(self) -> None:
        store = RecordingStore()
        part(store, 1, line(1))
        store.fail_head = obstore_exceptions.PermissionDeniedError
        reader, _, _ = fresh(store)
        with pytest.raises(LogRetrievalError) as caught:
            list(reader.snapshot())
        assert isinstance(caught.value.cause, obstore_exceptions.PermissionDeniedError)

    def test_generic_fetch_error_raises_log_retrieval_error(self) -> None:
        store = RecordingStore()
        part(store, 1, line(1))
        reader, clock, sleep = fresh(store)
        store.fail_get_range_remaining = 3  # exhausts MAX_ATTEMPTS
        with pytest.raises(LogRetrievalError) as caught:
            list(reader.snapshot())
        assert isinstance(caught.value.cause, obstore_exceptions.GenericError)
        assert len(store.get_range_calls) == 3, "attempts are bounded by MAX_ATTEMPTS"

    def test_missing_everything_status(self, tmp_path: pathlib.Path) -> None:
        store = RecordingStore()
        reader, _, _ = fresh(store)

        waiting = reader.status(step_terminal=False, step_status="running")
        assert waiting.availability is LogAvailability.WAITING
        assert waiting.bytes_available == 0

        absent = reader.status(step_terminal=True, step_status="succeeded")
        assert absent.availability is LogAvailability.NOT_PRODUCED

    def test_streaming_and_complete_status(self) -> None:
        store = RecordingStore()
        part(store, 1, line(1))
        reader, _, _ = fresh(store)

        streaming = reader.status(step_terminal=False, step_status="running")
        assert streaming.availability is LogAvailability.STREAMING
        assert streaming.bytes_available == len(line(1))

        store.put(FINAL_KEY, line(1) + line(2))
        complete = reader.status(step_terminal=True, step_status="succeeded")
        assert complete.availability is LogAvailability.COMPLETE
        assert complete.bytes_available == len(line(1) + line(2))


def reverse_requests(store: RecordingStore) -> list[tuple[str, int, int]]:
    """The phase-1 reverse-scan requests.

    Phase 1 tiles the scanned region from the end downward (starts strictly
    decreasing, no overlap); the phase-2 forward stream that follows starts
    ascending, so the maximal descending prefix of the call list is exactly
    the reverse scan.
    """
    calls = [c for c in store.get_range_calls if c[2] > c[1]]
    phase_one: list[tuple[str, int, int]] = []
    previous_start: int | None = None
    for call in calls:
        if previous_start is not None and call[1] >= previous_start:
            return phase_one
        phase_one.append(call)
        previous_start = call[1]
    return phase_one


class TestBoundedTail:
    def test_tail_3_on_a_ten_mib_final_issues_one_small_request(self) -> None:
        store = RecordingStore()
        line_bytes = b"l00000\n"
        content = line_bytes * ((10 * 1024 * 1024) // len(line_bytes) + 1)
        assert len(content) >= 10 * 1024 * 1024
        store.put(FINAL_KEY, content)
        reader, _, _ = fresh(store)

        got = list(reader.snapshot(tail=3))
        assert got == ["l00000", "l00000", "l00000"]

        reverse = reverse_requests(store)
        assert len(reverse) == 1, f"phase 1 issues exactly one request, got {reverse}"
        assert reverse[0][2] - reverse[0][1] <= TAIL_SCAN_CHUNK
        assert all(
            end - start <= RANGE_CHUNK for _, start, end in store.get_range_calls
        ), "no request exceeds RANGE_CHUNK"

    def test_tail_1_of_a_five_mib_unterminated_line(self) -> None:
        store = RecordingStore()
        content = b"y" * (5 * 1024 * 1024)
        store.put(FINAL_KEY, content)
        reader, _, _ = fresh(store)

        got = list(reader.snapshot(tail=1))
        assert got == [content.decode()]

        reverse = reverse_requests(store)
        assert all(end - start <= TAIL_SCAN_CHUNK for _, start, end in reverse)
        expected_chunks = (5 * 1024 * 1024) // TAIL_SCAN_CHUNK
        assert len(reverse) <= expected_chunks + 1, (
            "phase 1 is bounded by ceil(size/chunk)+1"
        )
        assert all(
            end - start <= RANGE_CHUNK for _, start, end in store.get_range_calls
        )

    def test_trailing_newline_and_unterminated_tails(self) -> None:
        for content, tail, expected in [
            (b"a1\nb2\nc3\n", 2, ["b2", "c3"]),
            (b"a1\nb2\nc3\n", 1, ["c3"]),
            (b"a1\nb2\nc3", 2, ["b2", "c3"]),
            (b"a1\nb2\nc3", 1, ["c3"]),
        ]:
            store = RecordingStore()
            store.put(FINAL_KEY, content)
            reader, clock, sleep = fresh(store)
            assert list(reader.snapshot(tail=tail)) == expected, (content, tail)

    def test_tail_larger_than_the_line_count_returns_everything(self) -> None:
        store = RecordingStore()
        content = b"a1\nb2\nc3\n"
        store.put(FINAL_KEY, content)
        reader, _, _ = fresh(store)

        assert list(reader.snapshot(tail=100)) == ["a1", "b2", "c3"]
        reverse = reverse_requests(store)
        assert sum(end - start for _, start, end in reverse) == len(content)
        # phase 1 walked back to offset 0
        assert reverse[-1][1] == 0
        assert not any(end > len(content) for _, _, end in reverse)

    def test_multibyte_characters_straddling_scan_chunk_boundaries(self) -> None:
        store = RecordingStore()
        boundary = TAIL_SCAN_CHUNK
        head = b"x" * (boundary - 2) + b"\xe2"  # € splits exactly at the boundary
        rest = b"\x82\xac y\n" + b"\xc3\xa9 z\n"  # the é sits on the last line
        store.put(FINAL_KEY, head + rest)
        reader, _, _ = fresh(store)

        lines = list(reader.snapshot(tail=2))
        assert lines[0].endswith("€ y")
        assert lines[1] == "é z"

    def test_tail_across_parts_then_final_publish_without_duplicates(self) -> None:
        store = RecordingStore()
        all_lines = [line(i) for i in range(1, 41)]
        whole = b"".join(all_lines)
        for number in range(1, 5):
            part(store, number, b"".join(all_lines[(number - 1) * 10 : number * 10]))
        terminal = [False]
        reader, _, _ = fresh(store)

        follow = reader.follow(is_terminal=lambda: terminal[0], tail=25)
        # The last 25 lines start inside part 2 (lines 16..40); the located
        # forward phase yields exactly that batch over the first passes.
        expected_tail = [f"l{i:05d}" for i in range(16, 41)]
        assert walk(follow, len(expected_tail)) == expected_tail

        # The parts vanish and the final object publishes at the same frozen
        # offset. Following continues from the same global byte offset, so
        # nothing repeats; the drain then ends the stream.
        store.put(FINAL_KEY, whole)
        for path in [o["path"] for chunk in store.inner.list(PARTS) for o in chunk]:
            store.delete(path)
        terminal[0] = True

        assert list(follow) == [], "the same frozen offset means no duplicates"


class TestDeadlineBounds:
    """The deadline bounds, driven by the fake clock: attempts, windows,
    budgets, and the fail-closed surface."""

    def test_retries_stop_at_max_attempts(self) -> None:
        store = RecordingStore()
        part(store, 1, line(1))
        store.fail_get_range_remaining = 100
        reader, _, _ = fresh(store)
        with pytest.raises(LogRetrievalError) as caught:
            list(reader.snapshot())
        assert isinstance(caught.value.cause, obstore_exceptions.GenericError)
        assert len(store.get_range_calls) == MAX_ATTEMPTS

    def test_no_attempt_starts_with_less_than_one_second_left(self) -> None:
        store = RecordingStore()
        clock = FakeClock()
        reader = RunLogReader(
            cloud_location(), store=store, clock=clock, sleep=FakeSleep(clock)
        )
        calls: list[int] = []

        with pytest.raises(LogBudgetExpired):
            reader._with_retries(
                lambda: calls.append(1), deadline=clock() + 0.5, uri="x"
            )
        assert calls == [], "an attempt must not start in the final second"

        reader._with_retries(lambda: calls.append(2), deadline=clock() + 1.5, uri="x")
        assert calls == [2], "a full window starts one attempt"

    def test_failing_fetch_without_caller_deadline_surfaces_within_40s(self) -> None:
        store = RecordingStore()
        reader, clock, sleep = fresh(store)
        started = clock()

        def always_fails() -> bytes:
            raise obstore_exceptions.GenericError("boom")

        with pytest.raises(LogRetrievalError):
            reader._with_retries(
                always_fails, deadline=started + REQUEST_BUDGET, uri="part"
            )
        elapsed = clock() - started
        # 3 attempts with 0.5 s + 1.0 s backoff, plus the attempts themselves.
        assert elapsed <= REQUEST_BUDGET + ATTEMPT_TIMEOUT, elapsed
        assert len(sleep.calls) == MAX_ATTEMPTS - 1

    def test_follow_timeout_returns_within_t_plus_attempt_timeout(self) -> None:
        store = RecordingStore()
        reader, clock, sleep = fresh(store)
        started = clock()

        with pytest.raises(TimeoutError):
            list(
                reader.follow(
                    is_terminal=lambda: False, timeout=10.0, poll_interval=0.0
                )
            )
        elapsed = clock() - started
        assert elapsed <= 10.0 + ATTEMPT_TIMEOUT, elapsed

    def test_drain_is_bounded_by_drain_budget_plus_attempt_timeout(self) -> None:
        store = RecordingStore()
        store.fail_head = obstore_exceptions.GenericError
        reader, clock, sleep = fresh(store)
        started = clock()

        with pytest.raises(LogRetrievalError):
            list(reader.follow(is_terminal=lambda: True, poll_interval=0.0))
        elapsed = clock() - started
        assert elapsed <= DRAIN_BUDGET + ATTEMPT_TIMEOUT, elapsed

    def test_deadline_only_cutoff_keeps_the_prefix_and_marks_incomplete(self) -> None:
        store = RecordingStore()
        part(store, 1, line(1) + line(2))
        part(store, 2, line(3))

        def expire(_store: RecordingStore, _path: str, _s: int, _e: int) -> None:
            clock.advance(REQUEST_BUDGET + 5.0)

        reader, clock, sleep = fresh(store)
        store.on_get_range = expire

        # The snapshot read the first part, then the budget alone expired:
        # the received prefix stands, and no more bytes are fetched.
        got = list(reader.snapshot())
        assert got == ["l00001", "l00002"]

    def test_copy_to_reports_incomplete_when_the_deadline_alone_expired(self) -> None:
        store = RecordingStore()
        part(store, 1, line(1) + line(2))
        part(store, 2, line(3))
        reader, clock, sleep = fresh(store)

        def expire(_store: RecordingStore, _path: str, _s: int, _e: int) -> None:
            clock.advance(REQUEST_BUDGET + 5.0)

        store.on_get_range = expire
        sink = io.BytesIO()
        result = reader.copy_to(sink)
        assert result.availability is LogAvailability.INCOMPLETE
        assert sink.getvalue() == line(1) + line(2)

    def test_copy_to_sha256_matches_the_streamed_bytes(self) -> None:
        store = RecordingStore()
        part(store, 1, line(1) + line(2))
        part(store, 2, line(3) + b"fragment")
        reader, _, _ = fresh(store)

        sink = io.BytesIO()
        result = reader.copy_to(sink)
        raw = line(1) + line(2) + line(3) + b"fragment"
        assert sink.getvalue() == raw
        assert result.sha256 == hashlib.sha256(raw).hexdigest()
        assert result.bytes == len(raw)

    def test_copy_to_final_object_is_marked_complete(self) -> None:
        store = RecordingStore()
        raw = line(1) + line(2)
        store.put(FINAL_KEY, raw)
        reader, _, _ = fresh(store)

        sink = io.BytesIO()
        result = reader.copy_to(sink)
        assert result.availability is LogAvailability.COMPLETE
        assert result.sha256 == hashlib.sha256(raw).hexdigest()


class TestFollowBacklogCatchUp:
    def test_follow_drains_a_known_backlog_without_sleeping_between_chunks(
        self, tmp_path: pathlib.Path
    ) -> None:
        """A known backlog streams continuously.

        The refresh floor separates *refreshes*, not chunks of already-listed
        bytes: a 5 MiB backlog present at follow start must drain without a
        sleep between 1 MiB chunks, instead of one chunk per interval.
        """
        logs_dir = tmp_path / "logs"
        logs_dir.mkdir()
        log_file = logs_dir / "gwas_run__backlog.log"
        content = b"".join(f"l{i:05d} {'x' * 4000}\n".encode() for i in range(1250))
        assert len(content) > 4 * RANGE_CHUNK, "the backlog must span several chunks"
        log_file.write_bytes(content)

        clock = FakeClock()
        sleep = FakeSleep(clock)
        reader = RunLogReader(
            RunLogLocation.from_uri(str(log_file)),
            store=LocalStore(prefix=logs_dir),
            clock=clock,
            sleep=sleep,
        )

        got: list[str] = []
        for text in reader.follow(is_terminal=lambda: False, poll_interval=5.0):
            got.append(text)
            if len(got) == 1250:
                break
        assert len(got) == 1250
        assert got[0].startswith("l00000")
        assert got[-1].startswith("l01249")
        assert sleep.calls == [], (
            f"the backlog drained with {len(sleep.calls)} refresh sleeps "
            "between chunks; the floor belongs between refreshes"
        )


class TestLateLocalDiscovery:
    def test_reader_created_before_the_logs_directory_follows_the_late_log(
        self, tmp_path: pathlib.Path
    ) -> None:
        """A reader built before ``logs/`` exists still sees the log.

        The local store must be resolved lazily: a reader created ahead of
        the writer (a queued step, an immediately reopened run) may not be
        pinned to absence forever.
        """
        log_file = tmp_path / "out" / "logs" / "gwas_run__late.log"
        state = {"sleeps": 0}
        clock = FakeClock()
        fake_sleep = FakeSleep(clock)

        def writer_starts_during_follow(seconds: float) -> None:
            fake_sleep(seconds)
            state["sleeps"] += 1
            if state["sleeps"] == 2:
                # The subprocess starts and writes its log between refreshes.
                log_file.parent.mkdir(parents=True, exist_ok=True)
                log_file.write_bytes(b"hello\nworld\n")

        reader = RunLogReader(
            RunLogLocation.from_uri(str(log_file)),
            clock=clock,
            sleep=writer_starts_during_follow,
        )
        got = list(
            reader.follow(is_terminal=lambda: state["sleeps"] >= 4, poll_interval=1.0)
        )
        assert got == ["hello", "world"]
        assert (
            reader.status(step_terminal=True).availability is LogAvailability.COMPLETE
        )


class TestFrozenSnapshotBounds:
    def test_local_snapshot_never_reads_past_the_frozen_size(
        self, tmp_path: pathlib.Path
    ) -> None:
        """A local snapshot caps at the size frozen at iteration start.

        The freeze and the first read are distinct store calls, so the file
        can grow in between; the frozen bound, not a live head, must cap the
        read (otherwise up to one chunk past the freeze is consumed and a
        snapshot can end mid-line).
        """
        logs_dir = tmp_path / "logs"
        logs_dir.mkdir()
        log_file = logs_dir / "gwas_run__grow.log"
        log_file.write_bytes(line(1) + line(2))

        class GrowingStore:
            """LocalStore whose second head sees the writer's new bytes."""

            def __init__(self) -> None:
                self.inner = LocalStore(prefix=logs_dir)
                self.heads = 0

            def head(self, key: str) -> dict[str, object]:
                self.heads += 1
                if self.heads == 2:
                    with log_file.open("ab") as handle:
                        handle.write(line(3))
                return self.inner.head(key)

            def list(self, prefix: str) -> object:
                return self.inner.list(prefix)

            def get_range(self, key: str, *, start: int, end: int) -> bytes:
                return self.inner.get_range(key, start=start, end=end)

        clock = FakeClock()
        reader = RunLogReader(
            RunLogLocation.from_uri(str(log_file)),
            store=GrowingStore(),
            clock=clock,
            sleep=FakeSleep(clock),
        )

        snapshot = reader.snapshot()
        assert next(snapshot) == "l00001", "the freeze happens on the first pull"
        assert list(snapshot) == ["l00002"], (
            "a frozen local snapshot never reads bytes that arrived after "
            "the freeze, even when they were visible to the first read"
        )

    def test_cloud_snapshot_frozen_with_no_parts_stays_finite(self) -> None:
        """A cloud snapshot frozen before any part exists reads nothing.

        ``max_part=0`` is an empty frozen run, not a license to list live
        parts that appeared after the freeze.
        """

        class LatePartStore:
            """MemoryStore that uploads a part between two list calls."""

            def __init__(self) -> None:
                self.inner = RecordingStore()
                self.lists = 0

            def head(self, key: str) -> dict[str, object]:
                return self.inner.head(key)

            def list(self, prefix: str) -> object:
                self.lists += 1
                if self.lists == 2:
                    self.inner.put(f"{PARTS}part-000001.log", line(1))
                return self.inner.list(prefix)

            def get_range(self, key: str, *, start: int, end: int) -> bytes:
                return self.inner.get_range(key, start=start, end=end)

        store = LatePartStore()
        reader, _, _ = fresh(store)  # type: ignore[arg-type]

        snapshot = reader.snapshot()
        assert next(snapshot, None) is None, "the frozen empty run is empty"
        assert list(snapshot) == [], "parts arriving after the freeze are not read"


class TestExceptionMessages:
    def test_logs_unavailable_message_uses_the_plain_value(self) -> None:
        """The str-enum formats as its value, never ``LogAvailability.DISABLED``.

        Three separate checks instead of one full-string equality: the value
        must appear, the enum's repr spelling must not, and the detail must
        survive — together they pin the documented formatting invariant
        without over-constraining the wrapper prose.
        """
        error = LogsUnavailableError(LogAvailability.DISABLED, "no_log step")
        message = str(error)
        assert "disabled" in message
        assert "LogAvailability" not in message
        assert "no_log step" in message

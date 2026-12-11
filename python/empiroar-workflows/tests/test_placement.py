"""Unit tests for DefaultPoolStrategy, status-event copying, and the walk."""

from __future__ import annotations

import empiroar.workflows.invokers.gcp.placement as placement_module
import pytest
from google.cloud.batch_v1.types import Job, JobStatus
from empiroar.workflows.invokers.gcp.instance_selector import ResolvedInstance
from empiroar.workflows.invokers.gcp.placement import (
    DefaultPoolStrategy,
    PlacementCandidate,
    PlacementDecision,
    PlacementObservation,
    PlacementWalk,
    is_zone_exhaustion,
    rewrite_machine_type_tag,
    status_event_descriptions,
)
from empiroar.workflows.model import ToolCommand


def _command(
    argv: tuple[str, ...] = ("empiroar", "wgr", "--output", "gs://out"),
    env: dict[str, str] | None = None,
) -> ToolCommand:
    return ToolCommand(step_key="wgr-00000", argv=argv, env=env or {})


def _instance(machine_type: str) -> ResolvedInstance:
    return ResolvedInstance(
        machine_type=machine_type, disk_type="pd-balanced", weight=1
    )


def _candidate(
    machine_type: str, command: ToolCommand | None = None
) -> PlacementCandidate:
    cmd = command if command is not None else _command()
    return PlacementCandidate(
        command=cmd, instance=_instance(machine_type), metadata={}
    )


class MutableClock:
    def __init__(self, value: float = 0.0) -> None:
        self.value = value
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        return self.value


def _walk(
    machines: tuple[str, ...],
    *,
    monkeypatch: pytest.MonkeyPatch | None = None,
    clock: MutableClock | None = None,
    grace_seconds: int = 600,
    max_passes: int | None = 1,
    on_demand: PlacementCandidate | None = None,
) -> PlacementWalk:
    if clock is not None:
        if monkeypatch is None:
            raise AssertionError("clock patching requires monkeypatch")
        monkeypatch.setattr(placement_module, "_monotonic", clock)
    return PlacementWalk(
        tuple(_candidate(machine) for machine in machines),
        grace_seconds=grace_seconds,
        run_id="0123456789abcdef0123456789abcdef",
        step_key="wgr-00000",
        ranker_name="weighted",
        max_passes=max_passes,
        on_demand=on_demand,
    )


def _abandon_current(walk: PlacementWalk, clock: MutableClock, job: str) -> object:
    """Drive the current attempt through the grace window and abandon it."""
    walk.record_attempt_job(job)
    exhausted = ("RESOURCE_POOL_EXHAUSTED",)
    walk.decide(PlacementObservation.SCHEDULED, exhausted)
    clock.value += 600.0
    assert (
        walk.decide(PlacementObservation.SCHEDULED, exhausted)
        is PlacementDecision.ABANDON
    )
    return walk.mark_abandoned(job)


class TestDefaultPoolStrategy:
    def test_one_record_per_ranked_machine_same_argv(self) -> None:
        command = _command()
        ranked = (_instance("n2-standard-8"), _instance("n2-standard-4"))
        records = DefaultPoolStrategy().candidates(command, ranked)
        assert len(records) == 2
        assert records[0].command.argv == command.argv
        assert records[1].command.argv == command.argv
        assert records[0].instance.machine_type == "n2-standard-8"
        assert records[1].instance.machine_type == "n2-standard-4"

    def test_rewrites_gc_batch_machine_type_tag_when_present(self) -> None:
        command = _command(
            argv=("empiroar", "wgr", "gc_batch/machine_type=n2-standard-8"),
            env={"gc_batch/machine_type": "n2-standard-8"},
        )
        ranked = (_instance("c4-highcpu-16"),)
        records = DefaultPoolStrategy().candidates(command, ranked)
        assert records[0].command.argv[-1] == "gc_batch/machine_type=c4-highcpu-16"
        assert records[0].command.env["gc_batch/machine_type"] == "c4-highcpu-16"

    def test_rewrites_machine_type_inside_a_comma_joined_tags_value(self) -> None:
        command = _command(
            argv=(
                "empiroar",
                "gwas",
                "--tags",
                "team=etx,gc_batch/machine_type=c4-highcpu-32,run=1",
            ),
        )
        records = DefaultPoolStrategy().candidates(
            command, (_instance("c4-highcpu-8"),)
        )
        assert records[0].command.argv[-1] == (
            "team=etx,gc_batch/machine_type=c4-highcpu-8,run=1"
        )

    def test_empty_ranked_order_yields_no_records(self) -> None:
        assert DefaultPoolStrategy().candidates(_command(), ()) == ()


class TestRewriteMachineTypeTag:
    _TAG = "gc_batch/machine_type="

    def test_standalone_token_is_replaced(self) -> None:
        argv = ("empiroar", "wgr", f"{self._TAG}n2-standard-8", "--keep")
        assert rewrite_machine_type_tag(argv, "c4-highcpu-16") == (
            "empiroar",
            "wgr",
            f"{self._TAG}c4-highcpu-16",
            "--keep",
        )

    def test_comma_list_after_tags_flag_keeps_other_tags(self) -> None:
        argv = ("--tags", f"a=1,{self._TAG}n2-standard-8,b=2")
        assert rewrite_machine_type_tag(argv, "c4-highcpu-8") == (
            "--tags",
            f"a=1,{self._TAG}c4-highcpu-8,b=2",
        )

    def test_tags_equals_form_is_rewritten(self) -> None:
        argv = (f"--tags=a=1,{self._TAG}n2-standard-8",)
        assert rewrite_machine_type_tag(argv, "c4-highcpu-8") == (
            f"--tags=a=1,{self._TAG}c4-highcpu-8",
        )

    def test_each_repeated_tags_flag_is_rewritten(self) -> None:
        argv = ("--tags", "a=1", "--tags", f"{self._TAG}n2-standard-8,b=2")
        assert rewrite_machine_type_tag(argv, "c4-highcpu-8") == (
            "--tags",
            "a=1",
            "--tags",
            f"{self._TAG}c4-highcpu-8,b=2",
        )

    def test_standalone_token_keeps_other_comma_joined_tags(self) -> None:
        argv = (f"{self._TAG}n2-standard-8,team=b",)
        assert rewrite_machine_type_tag(argv, "c4-highcpu-8") == (
            f"{self._TAG}c4-highcpu-8,team=b",
        )

    def test_argv_without_the_tag_is_returned_unchanged(self) -> None:
        argv = ("empiroar", "gwas", "--tags", "a=1,b=2", "--threads", "8")
        assert rewrite_machine_type_tag(argv, "c4-highcpu-8") == argv

    def test_value_that_merely_contains_the_prefix_mid_token_is_untouched(self) -> None:
        argv = ("--note", f"see {self._TAG}x")
        assert rewrite_machine_type_tag(argv, "c4-highcpu-8") == argv


class TestStatusEventDescriptions:
    def test_unset_status_events_are_not_iterated(self) -> None:
        # A real job whose status carries no events; the marshaler-blocking
        # wrapper field is never touched.
        assert status_event_descriptions(Job()) == ()

    def test_descriptions_are_copied_before_joining(self) -> None:
        job = Job(
            status=JobStatus(
                status_events=[
                    {"description": "ZONE_RESOURCE_POOL_EXHAUSTED"},
                    {"description": "retry"},
                ]
            )
        )
        copied = status_event_descriptions(job)
        assert copied == ("ZONE_RESOURCE_POOL_EXHAUSTED", "retry")
        assert is_zone_exhaustion(copied)
        assert not is_zone_exhaustion(("stockout EXHAUSTED",))


class TestPlacementWalk:
    def test_one_record_running_lands(self) -> None:
        walk = _walk(("n2-standard-8",))
        walk.record_attempt_job("jobs/one")
        assert walk.decide(PlacementObservation.RUNNING, ()) is PlacementDecision.LAND
        walk.mark_landed("jobs/one")
        assert walk.landed

    def test_quiet_or_other_on_last_does_not_finish_then_exhausts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = MutableClock(0.0)
        walk = _walk(("n2-standard-8",), monkeypatch=monkeypatch, clock=clock)
        walk.record_attempt_job("jobs/one")
        assert walk.decide(PlacementObservation.SCHEDULED, ()) is PlacementDecision.STAY
        assert not walk.finished
        assert walk.decide(PlacementObservation.OTHER, ()) is PlacementDecision.STAY
        assert not walk.finished
        descriptions = ("RESOURCE_POOL_EXHAUSTED",)
        assert (
            walk.decide(PlacementObservation.SCHEDULED, descriptions)
            is PlacementDecision.WAIT_EXHAUSTION
        )
        assert not walk.finished
        clock.value = 600.0
        assert (
            walk.decide(PlacementObservation.SCHEDULED, descriptions)
            is PlacementDecision.ABANDON
        )
        assert walk.mark_abandoned("jobs/one") is PlacementDecision.EXHAUST
        assert walk.finished

    def test_second_candidate_quiet_then_exhausts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = MutableClock(0.0)
        walk = _walk(
            ("n2-standard-8", "n2-standard-4"), monkeypatch=monkeypatch, clock=clock
        )
        walk.record_attempt_job("jobs/one")
        descriptions = ("RESOURCE_POOL_EXHAUSTED",)
        walk.decide(PlacementObservation.SCHEDULED, descriptions)
        clock.value = 600.0
        walk.decide(PlacementObservation.SCHEDULED, descriptions)
        assert walk.mark_abandoned("jobs/one") is PlacementDecision.ABANDON
        walk.record_attempt_job("jobs/two")
        assert walk.decide(PlacementObservation.OTHER, ()) is PlacementDecision.STAY
        assert walk.decide(PlacementObservation.SCHEDULED, ()) is PlacementDecision.STAY
        assert not walk.finished
        assert (
            walk.decide(PlacementObservation.SCHEDULED, descriptions)
            is PlacementDecision.WAIT_EXHAUSTION
        )
        clock.value = 1200.0
        assert (
            walk.decide(PlacementObservation.SCHEDULED, descriptions)
            is PlacementDecision.ABANDON
        )
        assert walk.mark_abandoned("jobs/two") is PlacementDecision.EXHAUST
        assert "jobs/one" in walk.exhaust_message()
        assert "jobs/two" in walk.exhaust_message()

    def test_terminal_failure_does_not_walk(self) -> None:
        walk = _walk(("n2-standard-8", "n2-standard-4"))
        walk.record_attempt_job("jobs/one")
        assert (
            walk.decide(PlacementObservation.TERMINAL_FAILURE, ())
            is PlacementDecision.FAIL
        )
        assert walk.index == 0

    def test_exhaustion_past_grace_abandons_and_advances(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = MutableClock(0.0)
        walk = _walk(
            ("n2-standard-8", "n2-standard-4"), monkeypatch=monkeypatch, clock=clock
        )
        walk.record_attempt_job("jobs/one")
        descriptions = ("ZONE_RESOURCE_POOL_EXHAUSTED in us-central1-a",)
        assert (
            walk.decide(PlacementObservation.SCHEDULED, descriptions)
            is PlacementDecision.WAIT_EXHAUSTION
        )
        clock.value = 600.0
        assert (
            walk.decide(PlacementObservation.SCHEDULED, descriptions)
            is PlacementDecision.ABANDON
        )
        assert walk.mark_abandoned("jobs/one") is PlacementDecision.ABANDON
        assert walk.index == 1
        assert walk.current.instance.machine_type == "n2-standard-4"

    def test_non_zone_exhaustion_stays_on_this_job(self) -> None:
        walk = _walk(("n2-standard-8", "n2-standard-4"))
        walk.record_attempt_job("jobs/one")
        assert (
            walk.decide(PlacementObservation.SCHEDULED, ("stockout EXHAUSTED",))
            is PlacementDecision.STAY
        )
        assert walk.index == 0

    def test_last_candidate_exhaust_names_every_attempt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = MutableClock(0.0)
        walk = _walk(("n2-standard-8",), monkeypatch=monkeypatch, clock=clock)
        walk.record_attempt_job("jobs/one")
        descriptions = ("RESOURCE_POOL_EXHAUSTED",)
        walk.decide(PlacementObservation.SCHEDULED, descriptions)
        clock.value = 600.0
        walk.decide(PlacementObservation.SCHEDULED, descriptions)
        assert walk.mark_abandoned("jobs/one") is PlacementDecision.EXHAUST
        message = walk.exhaust_message()
        assert "n2-standard-8" in message
        assert "jobs/one" in message
        assert "1 attempts" in message

    def test_progress_text_is_none_for_one_candidate(self) -> None:
        walk = _walk(("n2-standard-8",))
        walk.record_attempt_job("jobs/one")
        assert walk.progress_text() is None

    def test_progress_text_names_attempt_and_machine(self) -> None:
        walk = _walk(("n2-standard-8", "n2-standard-4", "n2-standard-2"))
        walk.record_attempt_job("jobs/one")
        walk.index = 1
        assert walk.progress_text() == "placing attempt 2/3 on n2-standard-4"


class TestMultiPassWalk:
    def test_default_is_a_single_pass_that_exhausts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = MutableClock(0.0)
        walk = _walk(("a", "b"), monkeypatch=monkeypatch, clock=clock)
        assert _abandon_current(walk, clock, "jobs/1") is PlacementDecision.ABANDON
        assert _abandon_current(walk, clock, "jobs/2") is PlacementDecision.EXHAUST
        assert walk.finished

    def test_end_of_pass_resets_to_the_first_candidate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = MutableClock(0.0)
        walk = _walk(("a", "b"), monkeypatch=monkeypatch, clock=clock, max_passes=2)
        _abandon_current(walk, clock, "jobs/1")
        assert _abandon_current(walk, clock, "jobs/2") is PlacementDecision.ABANDON
        assert walk.current.instance.machine_type == "a"
        assert walk.pass_number == 2
        assert not walk.finished
        _abandon_current(walk, clock, "jobs/3")
        assert _abandon_current(walk, clock, "jobs/4") is PlacementDecision.EXHAUST
        assert walk.finished

    def test_none_repeats_until_the_caller_stops(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = MutableClock(0.0)
        walk = _walk(("a", "b"), monkeypatch=monkeypatch, clock=clock, max_passes=None)
        for attempt in range(1, 21):
            assert (
                _abandon_current(walk, clock, f"jobs/{attempt}")
                is PlacementDecision.ABANDON
            )
        assert not walk.finished
        assert walk.pass_number == 11

    def test_a_single_candidate_repeats_when_passes_allow(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = MutableClock(0.0)
        walk = _walk(("a",), monkeypatch=monkeypatch, clock=clock, max_passes=3)
        assert _abandon_current(walk, clock, "jobs/1") is PlacementDecision.ABANDON
        assert _abandon_current(walk, clock, "jobs/2") is PlacementDecision.ABANDON
        assert _abandon_current(walk, clock, "jobs/3") is PlacementDecision.EXHAUST

    @pytest.mark.parametrize(
        ("candidates", "max_passes", "on_demand", "expected"),
        [
            (1, 1, False, False),
            (2, 1, False, True),
            (1, 2, False, True),
            (1, None, False, True),
            (1, 1, True, True),
        ],
    )
    def test_may_replace_the_job_only_when_it_can_be_abandoned_and_retried(
        self,
        candidates: int,
        max_passes: int | None,
        on_demand: bool,
        expected: bool,
    ) -> None:
        machines = tuple(f"m{index}" for index in range(candidates))
        walk = _walk(
            machines,
            max_passes=max_passes,
            on_demand=_candidate("m0") if on_demand else None,
        )
        assert walk.may_replace_job is expected

    def test_exhaust_message_names_every_attempt_across_passes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = MutableClock(0.0)
        walk = _walk(("a", "b"), monkeypatch=monkeypatch, clock=clock, max_passes=2)
        for attempt in range(1, 5):
            _abandon_current(walk, clock, f"jobs/{attempt}")
        message = walk.exhaust_message()
        assert message.startswith("no machine placed after 4 attempts")
        for attempt in range(1, 5):
            assert f"jobs/{attempt}" in message

    def test_progress_text_names_the_pass_only_for_multi_pass_walks(self) -> None:
        single = _walk(("a", "b"))
        multi = _walk(("a", "b"), max_passes=3)
        assert single.progress_text() == "placing attempt 1/2 on a"
        assert multi.progress_text() == "placing attempt 1/2 on a (pass 1/3)"
        assert _walk(("a", "b"), max_passes=None).progress_text() == (
            "placing attempt 1/2 on a (pass 1)"
        )


class TestOnDemandFallbackWalk:
    def _on_demand(self, machine_type: str) -> PlacementCandidate:
        return PlacementCandidate(
            command=_command(),
            instance=_instance(machine_type),
            metadata={},
            provisioning_model="STANDARD",
        )

    def test_is_tried_once_after_the_last_candidate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = MutableClock(0.0)
        walk = _walk(
            ("a", "b"),
            monkeypatch=monkeypatch,
            clock=clock,
            on_demand=self._on_demand("a"),
        )
        _abandon_current(walk, clock, "jobs/1")
        assert _abandon_current(walk, clock, "jobs/2") is PlacementDecision.ABANDON
        assert walk.current.provisioning_model == "STANDARD"
        assert walk.current.instance.machine_type == "a"
        assert _abandon_current(walk, clock, "jobs/3") is PlacementDecision.EXHAUST

    def test_is_excluded_from_repeated_passes_and_runs_after_the_final_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = MutableClock(0.0)
        walk = _walk(
            ("a", "b"),
            monkeypatch=monkeypatch,
            clock=clock,
            max_passes=2,
            on_demand=self._on_demand("a"),
        )
        models = []
        for attempt in range(1, 6):
            models.append(walk.current.provisioning_model)
            result = _abandon_current(walk, clock, f"jobs/{attempt}")
        assert models == [None, None, None, None, "STANDARD"]
        assert result is PlacementDecision.EXHAUST

    def test_progress_text_counts_the_on_demand_attempt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = MutableClock(0.0)
        walk = _walk(
            ("a",), monkeypatch=monkeypatch, clock=clock, on_demand=self._on_demand("a")
        )
        _abandon_current(walk, clock, "jobs/1")
        assert walk.progress_text() == "placing attempt 2/2 on a"


class TestLandedCandidate:
    def test_none_before_landing(self) -> None:
        walk = _walk(("a", "b"))
        assert walk.landed_candidate is None

    def test_is_the_candidate_the_walk_landed_on(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = MutableClock(0.0)
        walk = _walk(("a", "b"), monkeypatch=monkeypatch, clock=clock)
        _abandon_current(walk, clock, "jobs/1")
        walk.record_attempt_job("jobs/2")
        walk.mark_landed("jobs/2")
        assert walk.landed_candidate is not None
        assert walk.landed_candidate.instance.machine_type == "b"

    def test_a_job_that_fails_in_place_is_still_reported(self) -> None:
        walk = _walk(("a", "b"))
        walk.record_attempt_job("jobs/1")
        walk.mark_settled()
        assert walk.landed_candidate is not None
        assert walk.landed_candidate.instance.machine_type == "a"
        assert not walk.landed

    def test_is_none_when_every_attempt_was_abandoned(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = MutableClock(0.0)
        walk = _walk(("a",), monkeypatch=monkeypatch, clock=clock)
        _abandon_current(walk, clock, "jobs/1")
        assert walk.landed_candidate is None

    def test_multi_pass_reports_the_last_landed_candidate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = MutableClock(0.0)
        walk = _walk(("a", "b"), monkeypatch=monkeypatch, clock=clock, max_passes=2)
        for attempt in range(1, 3):
            _abandon_current(walk, clock, f"jobs/{attempt}")
        walk.record_attempt_job("jobs/3")
        walk.mark_landed("jobs/3")
        assert walk.landed_candidate is not None
        assert walk.landed_candidate.instance.machine_type == "a"

    def test_a_restart_replaces_the_landed_candidate_and_counts(self) -> None:
        walk = _walk(("a",))
        walk.record_attempt_job("jobs/1")
        walk.mark_landed("jobs/1")
        restarted = PlacementCandidate(
            command=_command(),
            instance=_instance("a"),
            metadata={},
            provisioning_model="STANDARD",
        )
        walk.record_restart(restarted, "jobs/2")
        assert walk.landed_candidate is restarted
        assert walk.restart_count == 1
        assert walk.attempt_jobs == ["jobs/1", "jobs/2"]

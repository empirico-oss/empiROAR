"""Metrics for an asset that invoked its tool more than once.

``WgrInvocationStrategy`` yields one config per population, so an
``ancestry=multi`` asset performs three sequential calls into a single output
root and writes three metadata sidecars. Two questions follow, and they are
answered by two different modules:

*Which sidecars are mine?* ``core/run_metadata.py``. The Dagster run id names no
sidecar at all, so the empiroar runs are carried explicitly -- on the
``OutputHandle`` for the producer, and in a ``.testkit-tool-runs.json`` marker for
every reader that arrives later without one.

*How do they combine?* ``core/run_metrics.py``. Summed for duration, maxed for
peak memory.

The failure these tests guard is quiet rather than loud: a plausible-looking
number attributed to the wrong set of runs.
"""

from __future__ import annotations

import json
import pathlib
import shutil
from typing import Any

import pytest

from empiroar.results import GwasResults
from empiroar.testkit.core.run_metadata import (
    TOOL_RUNS_MARKER,
    AmbiguousRunMetadataError,
    MissingRunMetadataError,
    read_tool_runs_marker,
    select_run_metadata_records,
    write_tool_runs_marker,
)
from empiroar.testkit.core.run_metrics import (
    aggregate_run_metrics,
    mem_resident_max_gib_of,
)
from fixture_run_metadata import (
    FAST_DURATION,
    FAST_RUN,
    GWAS_RUN_PREFIX,
    SLOW_DURATION,
    SLOW_RUN,
    metadata_payload,
    write_multi_run_sidecars,
)


def _multi_run_output(root: pathlib.Path, fixture: pathlib.Path) -> GwasResults:
    """A GWAS output whose tree holds two runs' sidecars."""
    shutil.copytree(fixture, root, dirs_exist_ok=False)
    write_multi_run_sidecars(root)
    return GwasResults.from_path(str(root))


class _Record:
    """The two fields aggregation reads, and nothing else."""

    def __init__(self, duration_seconds: float | None, peak_gib: float | None) -> None:
        self.duration_seconds = duration_seconds
        self.resource_profile = (
            None if peak_gib is None else {"mem_resident_max_gib": peak_gib}
        )


def test_aggregate_sums_duration_and_maxes_memory() -> None:
    """The combining rule follows what each metric physically measures."""
    aggregated = aggregate_run_metrics(
        [_Record(4.0, 1.5), _Record(6.0, 2.25), _Record(3.0, 0.5)]
    )

    assert aggregated is not None
    assert aggregated.duration_seconds == pytest.approx(13.0)
    assert aggregated.mem_resident_max_gib == pytest.approx(2.25)
    assert aggregated.record_count == 3


def test_aggregate_of_one_record_is_that_record() -> None:
    """Single-call assets are numerically untouched by aggregation.

    This is what makes the change safe to land against existing baselines: only
    multi-call assets see a different number.
    """
    aggregated = aggregate_run_metrics([_Record(7.25, 1.75)])

    assert aggregated is not None
    assert aggregated.duration_seconds == pytest.approx(7.25)
    assert aggregated.mem_resident_max_gib == pytest.approx(1.75)
    assert aggregated.record_count == 1


def test_aggregate_of_nothing_is_none() -> None:
    assert aggregate_run_metrics([]) is None


def test_a_call_without_a_recorded_duration_reports_no_duration() -> None:
    """A roar ``metadata.json`` may record no duration (burden, multicombo).

    Summing the calls that did record one would under-report the asset, so
    the duration is withheld; a valid memory peak is still reported.
    """
    assert aggregate_run_metrics([_Record(None, None)]) is None
    aggregated = aggregate_run_metrics([_Record(2.0, 1.0), _Record(None, 1.5)])
    assert aggregated is not None
    assert aggregated.duration_seconds is None
    assert aggregated.mem_resident_max_gib == pytest.approx(1.5)
    assert aggregated.record_count == 2


def test_unprofiled_runs_do_not_suppress_the_peak_of_profiled_ones() -> None:
    """An unprofiled call means "not measured", not "measured as zero"."""
    aggregated = aggregate_run_metrics([_Record(1.0, None), _Record(1.0, 2.0)])

    assert aggregated is not None
    assert aggregated.mem_resident_max_gib == pytest.approx(2.0)


def test_memory_is_none_when_no_run_was_profiled() -> None:
    aggregated = aggregate_run_metrics([_Record(1.0, None), _Record(1.0, None)])

    assert aggregated is not None
    assert aggregated.mem_resident_max_gib is None


def test_unknown_resource_profile_shape_raises() -> None:
    """Reading no value out of an unrecognized profile would read as unprofiled.

    Silently dropping the memory metric from a run that did profile itself is the
    kind of gap that makes a memory regression invisible, so the shape is checked.
    """

    class _Odd:
        resource_profile = "not a profile"

    with pytest.raises(TypeError):
        mem_resident_max_gib_of(_Odd())


def test_marker_round_trips(tmp_path: pathlib.Path) -> None:
    marker = write_tool_runs_marker(tmp_path, ("a", "b", "c"))

    assert marker == tmp_path / TOOL_RUNS_MARKER
    assert read_tool_runs_marker(tmp_path) == ("a", "b", "c")


def test_unmarked_directory_reads_as_no_ids(tmp_path: pathlib.Path) -> None:
    """Absence is ordinary: outputs testkit did not write have no marker."""
    assert read_tool_runs_marker(tmp_path) == ()


def test_malformed_marker_reads_as_no_ids(tmp_path: pathlib.Path) -> None:
    """A broken marker degrades to the single-sidecar contract, not a hard fail.

    It is metadata about metadata; failing a run over it would be worse than
    falling back to the behaviour of an output that never had one.
    """
    (tmp_path / TOOL_RUNS_MARKER).write_text("{not json", encoding="utf-8")

    assert read_tool_runs_marker(tmp_path) == ()


def test_marker_is_not_written_for_no_ids(tmp_path: pathlib.Path) -> None:
    assert write_tool_runs_marker(tmp_path, ()) is None
    assert not (tmp_path / TOOL_RUNS_MARKER).exists()


def test_selection_reads_the_marker_when_the_caller_names_nothing(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """The marker is what lets a reader-only consumer name the runs.

    An asset check receives an ``OutputReader``, and a promoted baseline is a bare
    retained directory -- neither ever sees the ``OutputHandle`` that carried the
    ids, so without the marker both are back to scanning.
    """
    root = tmp_path / "marked"
    reader = _multi_run_output(root, iter1_gwas_fixture)
    write_tool_runs_marker(root, (FAST_RUN, SLOW_RUN))

    records = select_run_metadata_records(
        reader.metadata, output_path=reader.output_path
    )

    assert [record.run_id for record in records] == [FAST_RUN, SLOW_RUN]
    aggregated = aggregate_run_metrics(records)
    assert aggregated is not None
    assert aggregated.duration_seconds == pytest.approx(FAST_DURATION + SLOW_DURATION)


def test_explicit_ids_win_over_the_marker(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """A caller that knows which runs it performed is the better authority.

    The marker is a record of a past materialization; the producer is describing
    the one happening now.
    """
    root = tmp_path / "override"
    reader = _multi_run_output(root, iter1_gwas_fixture)
    write_tool_runs_marker(root, (FAST_RUN, SLOW_RUN))

    records = select_run_metadata_records(
        reader.metadata, run_ids=(SLOW_RUN,), output_path=reader.output_path
    )

    assert [record.run_id for record in records] == [SLOW_RUN]


def test_unmarked_multi_sidecar_directory_still_refuses(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Without ids from either source, several sidecars remain unattributable.

    Admitting several records is licensed by *naming* them, not by their number;
    an unnamed pair is the original misattribution bug and must still raise.
    """
    reader = _multi_run_output(tmp_path / "unmarked", iter1_gwas_fixture)

    with pytest.raises(AmbiguousRunMetadataError):
        select_run_metadata_records(reader.metadata, output_path=reader.output_path)


def test_unmarked_single_sidecar_directory_resolves(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """One sidecar is unambiguous, so outputs predating the marker still work."""
    root = tmp_path / "sole"
    _multi_run_output(root, iter1_gwas_fixture)
    (root / "metadata" / f"{GWAS_RUN_PREFIX}{SLOW_RUN}.jsonl").unlink()
    reader = GwasResults.from_path(str(root))

    records = select_run_metadata_records(
        reader.metadata, output_path=reader.output_path
    )

    assert [record.run_id for record in records] == [FAST_RUN]


def test_selection_refuses_a_partial_set(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Missing one named run must fail, not quietly shrink the sum.

    A sum over two of three calls looks like a 33% improvement.
    """
    root = tmp_path / "partial"
    reader = _multi_run_output(root, iter1_gwas_fixture)

    with pytest.raises(MissingRunMetadataError) as excinfo:
        select_run_metadata_records(
            reader.metadata,
            run_ids=(FAST_RUN, "never-ran"),
            output_path=reader.output_path,
        )

    assert "never-ran" in str(excinfo.value)


def test_selection_rejects_a_non_accessor() -> None:
    """Validate the input rather than echoing an unrecognized object back."""

    class _Bare:
        duration_seconds = 1.0

    with pytest.raises(TypeError):
        select_run_metadata_records(_Bare(), output_path="/out")


def test_selection_of_no_accessor_is_empty() -> None:
    assert select_run_metadata_records(None, output_path="/out") == []


class _RecordsOnlyAccessor:
    """An accessor exposing ``to_records`` but no ``get``.

    Test doubles across this suite implement only the scan surface, so named
    selection has to work by indexing the records rather than by object read.
    """

    def __init__(self, records: list[Any]) -> None:
        self._records = records

    def to_records(self) -> list[Any]:
        return list(self._records)


def test_named_selection_works_without_a_get_method(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    root = tmp_path / "no_get"
    reader = _multi_run_output(root, iter1_gwas_fixture)
    accessor = _RecordsOnlyAccessor(list(reader.metadata.to_records()))

    records = select_run_metadata_records(
        accessor, run_ids=(SLOW_RUN,), output_path=str(root)
    )

    assert [record.run_id for record in records] == [SLOW_RUN]


def _write_run(root: pathlib.Path, run_id: str, duration: float) -> None:
    meta_dir = root / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / f"{GWAS_RUN_PREFIX}{run_id}.jsonl").write_text(
        json.dumps(metadata_payload(run_id, duration_seconds=duration)) + "\n",
        encoding="utf-8",
    )


def _perf_result(
    current_root: pathlib.Path,
    baseline_root: pathlib.Path,
) -> Any:
    from empiroar.testkit.core.checks.base import CheckContext
    from empiroar.testkit.core.checks.performance import PerfVsBaseline
    from empiroar.testkit.core.environment import EnvironmentClass
    from empiroar.testkit.core.value_objects import CodeVersion

    current = GwasResults.from_path(str(current_root))
    baseline = GwasResults.from_path(str(baseline_root))
    machine = next(iter(current.metadata.to_records())).machine_info
    return PerfVsBaseline().evaluate(
        CheckContext(
            outputs={"gwas_results": current},
            baseline=baseline,
            code_version=CodeVersion(
                build_profile="release", invocation_mechanism="pyo3"
            ),
            env_class=EnvironmentClass.from_machine_info(machine),
        )
    )


def test_perf_check_compares_aggregates_across_equal_call_counts(
    tmp_path: pathlib.Path,
) -> None:
    """Both sides sum, so a per-call regression is visible in the total.

    Sampling one call of each cannot see a regression confined to a call that is
    not the one sampled -- here the second, which doubles.
    """
    current = tmp_path / "current"
    baseline = tmp_path / "baseline"
    _write_run(current, "cur-a", 20.0)
    _write_run(current, "cur-b", 40.0)
    _write_run(baseline, "base-a", 20.0)
    _write_run(baseline, "base-b", 20.0)
    write_tool_runs_marker(current, ("cur-a", "cur-b"))
    write_tool_runs_marker(baseline, ("base-a", "base-b"))

    result = _perf_result(current, baseline)

    assert result.assessment == "fail"
    regressions = " ".join((result.details or {}).get("perf_regressions", []))
    assert "duration_seconds" in regressions


def test_perf_check_skips_when_the_call_count_changed(
    tmp_path: pathlib.Path,
) -> None:
    """A summed duration is only comparable against a sum over as many calls.

    Adding a population to the ancestry axis triples the total without anything
    getting slower; reporting that as a regression would train people to ignore
    the check.
    """
    current = tmp_path / "current"
    baseline = tmp_path / "baseline"
    _write_run(current, "cur-a", 20.0)
    _write_run(current, "cur-b", 20.0)
    _write_run(baseline, "base-a", 20.0)
    write_tool_runs_marker(current, ("cur-a", "cur-b"))
    write_tool_runs_marker(baseline, ("base-a",))

    result = _perf_result(current, baseline)

    assert result.assessment == "skip"
    assert result.skip_reason is not None
    assert "tool-call count changed" in result.skip_reason

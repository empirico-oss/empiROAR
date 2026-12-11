"""Run-metadata selection must never silently pick an arbitrary sidecar.

Several ``*_run__<run_id>.jsonl`` sidecars legitimately co-exist in one output
directory: repeated runs write into the same tree, and consolidating tiles
collects sidecars from every merged run. Reading ``records[0]`` then attributes
a different run's duration and failure counts to the run under inspection.

Every fixture here writes **two** sidecars with different durations; a
single-sidecar fixture cannot detect this class of bug.
"""

from __future__ import annotations

import json
import pathlib
import shutil
import types
from typing import Any, cast

import pytest

from empiroar.results import GwasResults
from empiroar.testkit.core.checks.performance import PerfVsBaseline
from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.run_metadata import (
    AmbiguousRunMetadataError,
    MissingRunMetadataError,
    resolve_run_metadata,
    select_run_metadata_records,
)
from fixture_run_metadata import (
    FAST_DURATION,
    FAST_RUN,
    SLOW_DURATION,
    SLOW_RUN,
    write_multi_run_sidecars,
)


def _multi_sidecar_gwas(
    root: pathlib.Path,
    iter1_gwas_fixture: pathlib.Path,
) -> GwasResults:
    """A GWAS output holding two sidecars from two different runs."""
    shutil.copytree(iter1_gwas_fixture, root, dirs_exist_ok=False)
    write_multi_run_sidecars(root)
    return GwasResults.from_path(str(root))


def test_resolver_selects_requested_run_among_several(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """``run_id`` addresses the sidecar directly rather than scanning."""
    reader = _multi_sidecar_gwas(tmp_path / "multi", iter1_gwas_fixture)
    assert len(reader.metadata.list_files()) == 2

    fast = resolve_run_metadata(
        reader.metadata, run_id=FAST_RUN, output_path=reader.output_path
    )
    slow = resolve_run_metadata(
        reader.metadata, run_id=SLOW_RUN, output_path=reader.output_path
    )

    assert fast.run_id == FAST_RUN
    assert fast.duration_seconds == pytest.approx(FAST_DURATION)
    assert slow.duration_seconds == pytest.approx(SLOW_DURATION)


def test_resolver_raises_when_ambiguous_without_run_id(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Without a ``run_id``, several sidecars must fail loudly, not guess."""
    reader = _multi_sidecar_gwas(tmp_path / "ambiguous", iter1_gwas_fixture)

    with pytest.raises(AmbiguousRunMetadataError) as excinfo:
        resolve_run_metadata(
            reader.metadata, run_id=None, output_path=reader.output_path
        )

    message = str(excinfo.value)
    assert FAST_RUN in message and SLOW_RUN in message


def test_resolver_returns_sole_record_without_run_id(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """One sidecar is unambiguous, so no ``run_id`` is required."""
    root = tmp_path / "single"
    reader = _multi_sidecar_gwas(root, iter1_gwas_fixture)
    (root / "metadata" / f"gwas_run__{SLOW_RUN}.jsonl").unlink()
    reader = GwasResults.from_path(str(root))

    record = resolve_run_metadata(
        reader.metadata, run_id=None, output_path=reader.output_path
    )
    assert record.run_id == FAST_RUN


def test_resolver_raises_when_no_sidecar_present(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "empty"
    (root / "metadata").mkdir(parents=True)
    reader = GwasResults.from_path(str(root))

    with pytest.raises(MissingRunMetadataError):
        resolve_run_metadata(
            reader.metadata, run_id=None, output_path=reader.output_path
        )


class _BareMetadata:
    """A single-run output's metadata: a record, not a run-id-keyed accessor."""

    duration_seconds = 2.5


def test_resolver_rejects_non_accessor() -> None:
    """The resolver validates its input instead of echoing it back.

    Returning an unrecognized object unchanged weakened the guarantee for every
    caller; the one caller that needs the bare-record passthrough now owns it.
    """
    with pytest.raises(TypeError):
        resolve_run_metadata(_BareMetadata(), run_id=None, output_path="/out")


def test_io_manager_passes_through_bare_metadata_object() -> None:
    """``dagster/io.py`` still reads single-run outputs that expose a record."""
    from empiroar.testkit.dagster.io import _metadata_records_for_reader

    bare = _BareMetadata()
    reader = types.SimpleNamespace(metadata=bare, output_path="/out")

    assert _metadata_records_for_reader(cast(Any, reader), tool_run_ids=()) == [bare]


@pytest.mark.parametrize("has_summary", [True, False])
def test_reader_without_run_metadata_uses_its_dataset_summary(
    tmp_path: pathlib.Path, has_summary: bool
) -> None:
    """``RoarDataset`` has no ``metadata`` yet; its summary supplies metrics."""
    from empiroar.results import RoarDataset
    from empiroar.testkit.core.run_metadata import run_metadata_accessor
    from empiroar.testkit.dagster.io import _metadata_records_for_reader

    if has_summary:
        (tmp_path / "metadata.json").write_text(
            json.dumps({"total_sample_count": 1, "sample_ids": ["s1"]}),
            encoding="utf-8",
        )
    dataset = RoarDataset.from_path(str(tmp_path))

    assert run_metadata_accessor(dataset) is None
    records = _metadata_records_for_reader(dataset, tool_run_ids=("convert-run",))
    assert records == ([dataset.summary] if has_summary else [])
    assert select_run_metadata_records(None, output_path=str(tmp_path)) == []


def test_selection_does_not_mask_run_accessor_type_errors(
    tmp_path: pathlib.Path,
) -> None:
    class BrokenRunAccessor:
        def get(self, run_id: str) -> Any:
            """Reproduce an internal payload failure for the requested run_id."""
            raise TypeError("invalid run payload")

        def to_records(self) -> Any:
            """Reject a fallback scan; takes no arguments."""
            raise AssertionError("must not fall back to scanning")

    accessor = BrokenRunAccessor()
    with pytest.raises(TypeError, match="invalid run payload"):
        resolve_run_metadata(accessor, run_id="run", output_path=str(tmp_path))
    with pytest.raises(TypeError, match="invalid run payload"):
        select_run_metadata_records(
            accessor, run_ids=("run",), output_path=str(tmp_path)
        )


def test_perf_vs_baseline_refuses_ambiguous_metadata(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """perf-vs-baseline must not benchmark against an arbitrarily chosen run.

    Before the fix this returned a ``pass``/``fail`` computed from whichever
    sidecar happened to be listed first; the duration compared could belong to
    an unrelated run.
    """
    from empiroar.testkit.core.checks.base import CheckContext
    from empiroar.testkit.core.value_objects import CodeVersion

    current = _multi_sidecar_gwas(tmp_path / "current", iter1_gwas_fixture)
    baseline = _multi_sidecar_gwas(tmp_path / "baseline", iter1_gwas_fixture)
    machine = current.metadata.get(FAST_RUN).machine_info

    result = PerfVsBaseline().evaluate(
        CheckContext(
            outputs={"gwas_results": current},
            baseline=baseline,
            code_version=CodeVersion(
                build_profile="release", invocation_mechanism="pyo3"
            ),
            env_class=EnvironmentClass.from_machine_info(machine),
        )
    )

    assert result.assessment in {"fail", "skip"}
    reported = json.dumps(
        {"details": dict(result.details or {}), "skip_reason": result.skip_reason}
    )
    assert "sidecar" in reported

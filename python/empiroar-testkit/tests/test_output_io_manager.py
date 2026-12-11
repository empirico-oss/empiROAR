"""Tests for OutputIOManager provenance metadata and load_input."""

from __future__ import annotations

import json
import pathlib
import shutil

import dagster as dg
import pytest


from empiroar.results import GwasResults

from empiroar.testkit.core.interfaces import OutputHandle
from empiroar.testkit.core.run_metadata import (
    MissingRunMetadataError,
    read_tool_runs_marker,
)
from empiroar.testkit.dagster.addressing import OutputAddressing
from empiroar.testkit.dagster.io import (
    DURATION_SECONDS_METADATA_KEY,
    MEM_RESIDENT_MAX_GIB_METADATA_KEY,
    OUTPUT_TYPE_METADATA_KEY,
    RUN_METADATA_RECORDS_METADATA_KEY,
    TOOL_RUN_IDS_METADATA_KEY,
    OutputIOManager,
    provenance_metadata,
)
from empiroar.testkit.dagster.history import DeltaHistoryStore
from fixture_run_metadata import (
    FAST_DURATION,
    FAST_RUN,
    GWAS_RUN_PREFIX,
    metadata_payload,
    write_multi_run_sidecars,
)


def test_provenance_metadata_from_fixture(iter1_gwas_fixture: pathlib.Path) -> None:
    """The handle names its tool run; the fixture tree holds another run's too.

    ``tool_run_ids`` is what makes the duration attributable: the iter1 fixture
    ships ``run001`` and ``run002``, so a handle that named neither would be
    picking between them.
    """
    handle = OutputHandle(
        root_dir=str(iter1_gwas_fixture),
        output_type="gwas_results",
        run_id="dagster-run",
        tool_run_ids=("run001",),
        tool="gwas",
    )
    metadata = provenance_metadata(handle)
    assert metadata[DURATION_SECONDS_METADATA_KEY].value == pytest.approx(1.0)
    # A single call keeps the metric set it always had: no record count, because
    # there is nothing to disambiguate.
    assert RUN_METADATA_RECORDS_METADATA_KEY not in metadata


def test_provenance_metadata_sums_durations_across_tool_calls(
    iter1_gwas_fixture: pathlib.Path,
) -> None:
    """An asset that invoked its tool twice reports the cost of both calls.

    ``WgrInvocationStrategy`` runs once per population, so a multi-ancestry asset
    performs several sequential calls into one output root. Reporting one call's
    duration under-reports by roughly the call count, and can drop the value under
    ``DURATION_FLOOR_SECONDS`` -- which slackens the perf tolerance from 15% to
    50% on exactly the asset whose regression is being looked for.
    """
    handle = OutputHandle(
        root_dir=str(iter1_gwas_fixture),
        output_type="gwas_results",
        run_id="dagster-run",
        tool_run_ids=("run001", "run002"),
        tool="gwas",
    )
    metadata = provenance_metadata(handle)

    assert metadata[DURATION_SECONDS_METADATA_KEY].value == pytest.approx(2.0)
    assert metadata[RUN_METADATA_RECORDS_METADATA_KEY].value == 2
    assert metadata[TOOL_RUN_IDS_METADATA_KEY].value == "run001, run002"


def test_provenance_metadata_excludes_runs_the_asset_did_not_perform(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """A neighbouring run's sidecar stays out of the aggregate.

    Consolidated output trees collect sidecars from merged runs, so "every sidecar
    in the directory" is not the same set as "every call this asset made". Naming
    the runs is what separates them; a directory scan cannot.
    """
    root = tmp_path / "consolidated"
    shutil.copytree(iter1_gwas_fixture, root)
    write_multi_run_sidecars(root)
    (root / "metadata" / f"{GWAS_RUN_PREFIX}mine.jsonl").write_text(
        json.dumps(metadata_payload("mine", duration_seconds=3.5)) + "\n",
        encoding="utf-8",
    )

    handle = OutputHandle(
        root_dir=str(root),
        output_type="gwas_results",
        run_id="dagster-run",
        tool_run_ids=("mine", FAST_RUN),
        tool="gwas",
    )
    metadata = provenance_metadata(handle)

    # 3.5 + FAST_DURATION, with SLOW_DURATION (the unnamed neighbour) absent.
    assert metadata[DURATION_SECONDS_METADATA_KEY].value == pytest.approx(
        3.5 + FAST_DURATION
    )
    assert metadata[RUN_METADATA_RECORDS_METADATA_KEY].value == 2


def test_provenance_metadata_refuses_a_partial_aggregate(
    iter1_gwas_fixture: pathlib.Path,
) -> None:
    """A named run with no sidecar fails rather than silently summing the rest.

    Dropping the missing call would under-report the total by that call's cost --
    the same failure mode as reading one sidecar, but harder to notice because the
    number looks plausible.
    """
    handle = OutputHandle(
        root_dir=str(iter1_gwas_fixture),
        output_type="gwas_results",
        run_id="dagster-run",
        tool_run_ids=("run001", "never-ran"),
        tool="gwas",
    )
    with pytest.raises(MissingRunMetadataError):
        provenance_metadata(handle)


def test_provenance_metadata_maxes_peak_memory(tmp_path: pathlib.Path) -> None:
    """Peak resident memory is a high-water mark, so it is maxed, not summed.

    Sequential calls never overlap, so the asset's peak is the largest single
    peak. A sum would report a figure the machine never reached and would cross
    ``MEMORY_FLOOR_GIB`` upward, relaxing the memory tolerance for an asset that
    is comfortably inside it.
    """
    root = tmp_path / "peaks"
    (root / "metadata").mkdir(parents=True)
    for run_id, peak in (("low", 1.0), ("high", 2.5)):
        payload = metadata_payload(run_id, duration_seconds=1.0)
        payload["resource_profile"]["mem_resident_max_gib"] = peak
        (root / "metadata" / f"{GWAS_RUN_PREFIX}{run_id}.jsonl").write_text(
            json.dumps(payload) + "\n", encoding="utf-8"
        )

    handle = OutputHandle(
        root_dir=str(root),
        output_type="gwas_results",
        run_id="dagster-run",
        tool_run_ids=("low", "high"),
        tool="gwas",
    )
    metadata = provenance_metadata(handle)

    assert metadata[MEM_RESIDENT_MAX_GIB_METADATA_KEY].value == pytest.approx(2.5)
    assert metadata[DURATION_SECONDS_METADATA_KEY].value == pytest.approx(2.0)


def test_provenance_metadata_for_roar_dataset(tmp_path: pathlib.Path) -> None:
    """ROAR has no run-metadata accessor yet; its dataset summary supplies metrics.

    Named tool runs cannot address it, so the whole-dataset summary is used.
    """
    import json

    out_dir = tmp_path / "roar_out"
    out_dir.mkdir()
    (out_dir / "metadata.json").write_text(
        json.dumps(
            {
                "total_sample_count": 1,
                "total_entity_count": 1,
                "sample_ids": ["s0"],
                "description": "fixture",
                "file_mappings": [],
                "package_version": "test",
                "last_updated_utc": "2026-07-10T00:00:00Z",
                "duration_seconds": 2.5,
            }
        ),
        encoding="utf-8",
    )

    handle = OutputHandle(
        root_dir=str(out_dir),
        output_type="roar_dataset",
        run_id="run001",
        tool_run_ids=("convert-run",),
        tool="convert",
    )
    metadata = provenance_metadata(handle)
    assert metadata[OUTPUT_TYPE_METADATA_KEY].value == "roar_dataset"
    assert metadata[DURATION_SECONDS_METADATA_KEY].value == pytest.approx(2.5)


def test_provenance_metadata_for_roar_without_summary(
    tmp_path: pathlib.Path,
) -> None:
    handle = OutputHandle(
        root_dir=str(tmp_path),
        output_type="roar_dataset",
        run_id="run001",
        tool_run_ids=("convert-run",),
        tool="convert",
    )
    assert DURATION_SECONDS_METADATA_KEY not in provenance_metadata(handle)


def test_load_input_returns_typed_reader_from_producing_run(
    iter1_gwas_fixture: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    storage_root = tmp_path / "storage"
    addressing = OutputAddressing(storage_root=str(storage_root))
    fixture = iter1_gwas_fixture

    @dg.asset(io_manager_key="output_io")
    def upstream(
        context,
        output_addressing: OutputAddressing,
    ) -> OutputHandle:
        asset_key = "/".join(context.asset_key.path)
        out_dir = output_addressing.allocate(asset_key, context.run.run_id)
        shutil.copytree(fixture, out_dir, dirs_exist_ok=True)
        return OutputHandle(
            root_dir=out_dir,
            output_type="gwas_results",
            run_id=context.run.run_id,
            tool_run_ids=("run001",),
            tool="gwas",
        )

    @dg.asset(
        ins={
            "upstream": dg.AssetIn(
                key=upstream.key,
                metadata={"output_type": "gwas_results"},
            )
        },
    )
    def downstream(upstream: GwasResults) -> str:
        assert upstream.output_path
        return upstream.output_path

    history_store = DeltaHistoryStore(root=str(tmp_path / "history_store"))
    resources = {
        "output_addressing": addressing,
        "history_store": history_store,
        "output_io": OutputIOManager(
            output_addressing=addressing,
            history_store=history_store,
        ),
    }

    result = dg.materialize([upstream, downstream], resources=resources)
    assert result.success

    upstream_materialization = _latest_materialization(result, upstream.key)
    assert OUTPUT_TYPE_METADATA_KEY in upstream_materialization.metadata
    assert (
        upstream_materialization.metadata[OUTPUT_TYPE_METADATA_KEY].value
        == "gwas_results"
    )
    assert DURATION_SECONDS_METADATA_KEY in upstream_materialization.metadata

    # The ids also land beside the bytes: an asset check receives an
    # ``OutputReader`` and a promoted baseline outlives the run that wrote it, so
    # the marker is the only way either can name the runs behind the numbers.
    handle_path = upstream_materialization.metadata["output_handle"].value
    assert read_tool_runs_marker(str(handle_path)) == ("run001",)


def _latest_materialization(
    result: dg.ExecuteInProcessResult,
    asset_key: dg.AssetKey,
) -> dg.AssetMaterialization:
    for event in reversed(result.all_events):
        if event.event_type_value != "ASSET_MATERIALIZATION":
            continue
        data = event.event_specific_data
        materialization = getattr(data, "materialization", None)
        if not isinstance(materialization, dg.AssetMaterialization):
            continue
        if materialization.asset_key == asset_key:
            return materialization
    raise AssertionError(f"no materialization for {asset_key}")

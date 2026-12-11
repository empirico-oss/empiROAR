"""Round trip of the MR readers over a written output tree.

`test_schema_alignment.py` pins the record types against the Rust schemas, and the
Rust tests pin the *engine*. Neither covers the layer between: `MrResults` /
`MrInstrumentsResults` resolving a run root, translating batches into records, and
finding the sidecar that lives beside the tables rather than inside them.

The fixture is written here rather than produced by running the CLI so this stays a
unit test -- no MKL, no binary, no S3. Its shape is copied from a real run:
`mr_results/` and `mr_instruments/` as siblings of `metadata/`, partitioned on
`outcome_id` alone with `exposure_id` a file column. Leaves are named after the run
that wrote them (`<run_id>-part-001.parquet`): a partition directory can hold
one leaf per run, and the readers must treat every leaf as part of the partition.
"""

from __future__ import annotations

import json
import pathlib

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from empiroar.results import (
    MrInstrumentsResults,
    MrResults,
    outcomes,
)

RUN_ID = "test-run-id"
RUN_PART_LEAF = f"{RUN_ID}-part-001.parquet"


def _physical(schema: pa.Schema, partition_columns: tuple[str, ...]) -> pa.Schema:
    """Drop the Hive partition columns, as the writer does.

    A reader that only works when the partition column is *also* in the file body is
    the `ld-clump --gwas-results` defect; writing the fixture the way the writer does
    is what keeps this test honest about it.
    """
    return pa.schema([f for f in schema if f.name not in partition_columns])


def _write_table(
    root: pathlib.Path,
    schema_ipc: bytes,
    rows: list[dict[str, object]],
    leaf_name: str = RUN_PART_LEAF,
) -> None:
    import io

    schema = pa.ipc.open_stream(io.BytesIO(schema_ipc)).schema
    physical = _physical(schema, ("outcome_id",))
    by_outcome: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_outcome.setdefault(str(row["outcome_id"]), []).append(row)

    for outcome_id, partition_rows in by_outcome.items():
        leaf = root / f"outcome_id={outcome_id}"
        leaf.mkdir(parents=True, exist_ok=True)
        columns = {
            field.name: pa.array(
                [r.get(field.name) for r in partition_rows], type=field.type
            )
            for field in physical
        }
        # The leaf is named after the run that wrote it: one
        # `<run_id>-part-001.parquet` per run, never a fixed file name.
        pq.write_table(pa.table(columns, schema=physical), leaf / leaf_name)


def _sidecar(
    root: pathlib.Path,
    *,
    n_pairs_planned: int,
    estimates: int,
    run_id: str = RUN_ID,
) -> None:
    meta = root / "metadata"
    meta.mkdir(parents=True, exist_ok=True)
    envelope = {
        "metadata_schema_version": 3,
        "parameter_resolution": [],
        "analysis_type": "causal_pairwise_mr",
        "run_id": run_id,
        "created_at": "2026-08-18T00:00:00Z",
        "output_root": str(root),
        "duration_seconds": 1.5,
        "tool_version": "0.0.0",
        "git_commit_hash": "deadbeef",
        "machine_info": {
            "os": "linux",
            "arch": "x86_64",
            "num_cpus": 8,
            "cpu_info": "test",
            "blas_backend": "test",
            "total_ram_gb": 16.0,
        },
        "tags": ["unit-test"],
        "analysis_specific": {
            "inputs": {
                "exposure_ids": ["exposure", "outcome"],
                "outcome_ids": ["exposure", "outcome"],
                "n_traits": 2,
                "n_pairs_planned": n_pairs_planned,
                "output_path": str(root),
                "trait_correlation_supplied": False,
                "ld_consulted": False,
            },
            "parameters": {
                "methods": ["ivw_fe"],
                "pair_policy": "full_grid",
                "num_threads": 2,
                "write_mode": "error-if-exists",
                "instrument_p_threshold": 5e-8,
                "chromosomes": None,
                "output_min_p": 2.2250738585072014e-308,
                "weak_instrument_f_threshold": 10.0,
                "trait_correlation_floor": None,
                "trait_correlation_floor_rejected": False,
                "decline_recording": "counts",
            },
            "outputs": {
                "estimate_rows": estimates,
                "instrument_rows": 2,
                "staged_files": 4,
            },
            "counts": {
                "estimates": estimates,
                "failed_fits": 0,
                "caveated_fits": 0,
                "declined": 0,
                "self_pairs_skipped": 2,
                "failed_exposures": 0,
                "exposures_without_instruments": 0,
                "pairs_abandoned": 0,
            },
            "timing": {"total_seconds": 1.5, "fit_seconds": 1.0, "write_seconds": 0.5},
            "error_summary": {
                "totals": {
                    "n_rows_with_exceptions": 0,
                    "work_units_planned": 2,
                    "work_units_with_results": 2,
                    "work_units_with_exceptions": 0,
                    "work_units_with_failures": 0,
                    "work_units_with_diagnostics": 0,
                    "exceptions_per_kind": {},
                    "failures_per_kind": {},
                    "diagnostics_per_kind": {},
                }
            },
        },
    }
    (meta / f"causal_pairwise_mr__{run_id}.jsonl").write_text(
        json.dumps(envelope), encoding="utf-8"
    )


def _estimate_row(
    outcome_id: str, exposure_id: str, beta: float | None
) -> dict[str, object]:
    """One estimate row with every field the physical schema requires."""
    return {
        "outcome_id": outcome_id,
        "exposure_id": exposure_id,
        "method_id": "ivw_fe",
        "analysis_type": "mr_ivw_fe",
        "n_exposures": 1,
        "environment_ids": "",
        "n_environments": 0,
        "beta": beta,
        "standard_error": 0.01 if beta is not None else None,
        "p_value": 1e-30 if beta is not None else None,
        "n_instruments_supplied": 3,
        "n_instruments_used": 3,
    }


def _instrument_row(outcome_id: str, exposure_id: str) -> dict[str, object]:
    """One selected instrument row with every field the schema requires."""
    return {
        "outcome_id": outcome_id,
        "exposure_id": exposure_id,
        "variant_id": "1:100:A:G",
        "chrom": "1",
        "position": 100,
        "effect_allele": "G",
        "other_allele": "A",
        "allele_flipped": False,
        "beta_exposure": 0.2,
        "beta_outcome": 0.1,
        "wald_ratio": 0.5,
        "selected": True,
    }


@pytest.fixture
def mr_multi_run(tmp_path: pathlib.Path) -> pathlib.Path:
    """A multi-run root: two runs' leaves in the same partition.

    The fixture's ``outcome_id=outcome`` partition directory holds one leaf
    per run id (``run-a-part-001.parquet`` beside
    ``run-b-part-001.parquet``) and one sidecar per run lives under
    ``metadata/``. This multi-leaf fixture checks the reader union rule
    independently of MR's writer admission rules.
    """
    import empiroar.core._empiroar as _ext

    root = tmp_path / "mr_out"
    _write_table(
        root / "mr_results",
        _ext.mr_results_schema_ipc(),
        [_estimate_row("outcome", "exposure", 0.5)],
        leaf_name="run-a-part-001.parquet",
    )
    _write_table(
        root / "mr_results",
        _ext.mr_results_schema_ipc(),
        [
            _estimate_row("outcome", "exposure2", -0.25),
            _estimate_row("outcome", "exposure3", 2.0),
        ],
        leaf_name="run-b-part-001.parquet",
    )
    _write_table(
        root / "mr_instruments",
        _ext.mr_instruments_results_schema_ipc(),
        [_instrument_row("outcome", "exposure")],
        leaf_name="run-a-part-001.parquet",
    )
    _write_table(
        root / "mr_instruments",
        _ext.mr_instruments_results_schema_ipc(),
        [_instrument_row("outcome", "exposure2")],
        leaf_name="run-b-part-001.parquet",
    )
    _sidecar(root, n_pairs_planned=4, estimates=1, run_id="run-a")
    _sidecar(root, n_pairs_planned=4, estimates=2, run_id="run-b")
    return root


@pytest.fixture
def mr_run(tmp_path: pathlib.Path) -> pathlib.Path:
    """A two-estimate run root, shaped like the real writer's output."""
    import empiroar.core._empiroar as _ext

    root = tmp_path / "mr_out"
    _write_table(
        root / "mr_results",
        _ext.mr_results_schema_ipc(),
        [
            {
                "outcome_id": "outcome",
                "exposure_id": "exposure",
                "method_id": "ivw_fe",
                "analysis_type": "mr_ivw_fe",
                "n_exposures": 1,
                "environment_ids": "",
                "n_environments": 0,
                "beta": 0.5,
                "standard_error": 0.01,
                "p_value": 1e-30,
                "n_instruments_supplied": 3,
                "n_instruments_used": 3,
            },
            {
                "outcome_id": "exposure",
                "exposure_id": "outcome",
                "method_id": "ivw_fe",
                "analysis_type": "mr_ivw_fe",
                "n_exposures": 1,
                "environment_ids": "",
                "n_environments": 0,
                "beta": 2.0,
                "standard_error": 0.04,
                "p_value": 1e-20,
                "n_instruments_supplied": 3,
                "n_instruments_used": 3,
            },
        ],
    )
    _write_table(
        root / "mr_instruments",
        _ext.mr_instruments_results_schema_ipc(),
        [
            {
                "outcome_id": "outcome",
                "exposure_id": "exposure",
                "variant_id": "1:100:A:G",
                "chrom": "1",
                "position": 100,
                "effect_allele": "G",
                "other_allele": "A",
                "allele_flipped": False,
                "beta_exposure": 0.2,
                "beta_outcome": 0.1,
                "wald_ratio": 0.5,
                "selected": True,
            },
            {
                "outcome_id": "exposure",
                "exposure_id": "outcome",
                "variant_id": "1:100:A:G",
                "chrom": "1",
                "position": 100,
                "effect_allele": "G",
                "other_allele": "A",
                "allele_flipped": False,
                "beta_exposure": 0.1,
                "beta_outcome": 0.2,
                "wald_ratio": 2.0,
                "selected": True,
            },
        ],
    )
    _sidecar(root, n_pairs_planned=4, estimates=2)
    return root


def test_from_run_root_reads_rows_and_recovers_the_partition_column(
    mr_run: pathlib.Path,
) -> None:
    """`outcome_id` is only in the path, so recovering it is the reader's job."""
    res = MrResults.from_run_root(str(mr_run))
    rows = {(r.exposure_id, r.outcome_id): r for r in res.results.to_records()}
    assert set(rows) == {("exposure", "outcome"), ("outcome", "exposure")}
    assert rows[("exposure", "outcome")].beta == pytest.approx(0.5)
    assert rows[("outcome", "exposure")].beta == pytest.approx(2.0)


def test_has_estimate_discriminates_rather_than_error_kind(
    tmp_path: pathlib.Path,
) -> None:
    """`has_estimate` keys on `beta`, so a caveat row and a failed row differ.

    The shared fixture's rows all carry a `beta` and no `error_kind`, so this
    dedicated root builds the two shapes the discriminator exists for: a row
    that carries both an estimate and an `error_kind` (the caveat case) and a
    row with no estimate whose `error_kind` names the failure.
    """
    import empiroar.core._empiroar as _ext

    root = tmp_path / "mr_out"
    _write_table(
        root / "mr_results",
        _ext.mr_results_schema_ipc(),
        [
            {
                "outcome_id": "outcome",
                "exposure_id": "exposure",
                "method_id": "ivw_fe",
                "analysis_type": "mr_ivw_fe",
                "n_exposures": 1,
                "environment_ids": "",
                "n_environments": 0,
                "beta": 0.5,
                "standard_error": 0.01,
                "p_value": 1e-30,
                "n_instruments_supplied": 3,
                "n_instruments_used": 3,
                "error_kind": "caveat",
            },
            {
                "outcome_id": "outcome",
                "exposure_id": "outcome2",
                "method_id": "ivw_fe",
                "analysis_type": "mr_ivw_fe",
                "n_exposures": 1,
                "environment_ids": "",
                "n_environments": 0,
                "beta": None,
                "standard_error": None,
                "p_value": None,
                "n_instruments_supplied": 3,
                "n_instruments_used": 0,
                "error_kind": "failed",
            },
        ],
    )
    _sidecar(root, n_pairs_planned=4, estimates=1)

    res = MrResults.from_run_root(str(root))
    rows = {(r.exposure_id, r.error_kind): r for r in res.results.to_records()}
    assert set(rows) == {("exposure", "caveat"), ("outcome2", "failed")}
    caveat = rows[("exposure", "caveat")]
    failed = rows[("outcome2", "failed")]
    assert caveat.has_estimate is True
    assert caveat.beta == pytest.approx(0.5)
    assert failed.has_estimate is False
    assert failed.beta is None


def test_from_run_root_finds_the_sidecar_beside_the_tables(
    mr_run: pathlib.Path,
) -> None:
    """The reason `from_run_root` exists: the sidecar is not inside the table dir."""
    res = MrResults.from_run_root(str(mr_run))
    records = list(res.metadata.to_records())
    assert len(records) == 1
    metadata = records[0]
    assert metadata.analysis_type == "causal_pairwise_mr"
    assert metadata.run_id == RUN_ID
    analysis = metadata.analysis_specific
    assert analysis.inputs.n_pairs_planned == 4
    assert analysis.counts.estimates == 2
    assert analysis.counts.self_pairs_skipped == 2
    assert analysis.parameters.methods == ["ivw_fe"]


def test_an_absent_allowlist_reads_as_none_rather_than_a_zeroed_object(
    mr_run: pathlib.Path,
) -> None:
    """An unrestricted run omits the key, and the typed payload keeps it absent.

    The distinction matters: a zeroed summary would read as "an allowlist was supplied
    and matched nothing", which is a failed run rather than an unrestricted one.
    """
    res = MrResults.from_run_root(str(mr_run))
    inputs = list(res.metadata.to_records())[0].analysis_specific.inputs
    assert inputs.instrument_allowlist is None


def test_a_supplied_allowlist_parses_into_the_typed_payload(
    mr_run: pathlib.Path,
) -> None:
    """The provenance a reader needs to tell a restricted run from an unrestricted one."""
    sidecar = mr_run / "metadata" / f"causal_pairwise_mr__{RUN_ID}.jsonl"
    envelope = json.loads(sidecar.read_text(encoding="utf-8"))
    envelope["analysis_specific"]["inputs"]["instrument_allowlist"] = {
        "n_entries": 40,
        "n_exposures_covered": 2,
        "matches": {
            "variants_matched": 37,
            "exposures_with_matches": 2,
            "exposures_with_zero_matches": 0,
        },
    }
    sidecar.write_text(json.dumps(envelope), encoding="utf-8")

    res = MrResults.from_run_root(str(mr_run))
    inputs = list(res.metadata.to_records())[0].analysis_specific.inputs
    allowlist = inputs.instrument_allowlist
    assert allowlist is not None
    assert allowlist.n_entries == 40
    assert allowlist.n_exposures_covered == 2
    assert allowlist.matches.variants_matched == 37
    assert allowlist.matches.exposures_with_zero_matches == 0


def test_from_path_reads_rows_but_finds_no_sidecar(mr_run: pathlib.Path) -> None:
    """Pins the documented limitation, so the docs cannot drift from behaviour."""
    res = MrResults.from_path(str(mr_run / "mr_results"))
    assert len(list(res.results.to_records())) == 2
    assert list(res.metadata.to_records()) == []


def test_instruments_reader_shares_the_run_sidecar(mr_run: pathlib.Path) -> None:
    inst = MrInstrumentsResults.from_run_root(str(mr_run))
    rows = list(inst.results.to_records())
    assert len(rows) == 2
    assert sorted(r.wald_ratio for r in rows) == [
        pytest.approx(0.5),
        pytest.approx(2.0),
    ]
    # Both tables come from one stage and one run id.
    assert len(list(inst.metadata.to_records())) == 1


def test_outcome_filter_prunes_partitions(mr_run: pathlib.Path) -> None:
    """The partition-pruning claim the user guide makes about `outcomes()`."""
    res = MrResults.from_run_root(str(mr_run))
    assert res.results.count_rows() == 2
    filtered = res.results.filter(outcomes("outcome"))
    assert filtered.count_rows() == 1
    assert [r.outcome_id for r in filtered.to_records()] == ["outcome"]


def test_a_second_run_leaf_unions_into_the_row_count(
    mr_multi_run: pathlib.Path,
) -> None:
    """A second run's leaf sits beside the first run's; readers union them.

    A partition directory can hold one leaf per run, and the readers return
    the union of every leaf under the selected table root, so the row count
    is the sum of both runs' rows and the earlier run's rows are still
    present.
    """
    res = MrResults.from_run_root(str(mr_multi_run))
    assert res.results.count_rows() == 3
    betas = sorted(r.beta for r in res.results.to_records())
    assert betas == [pytest.approx(-0.25), pytest.approx(0.5), pytest.approx(2.0)]

    inst = MrInstrumentsResults.from_run_root(str(mr_multi_run))
    assert inst.results.count_rows() == 2
    exposures = sorted(r.exposure_id for r in inst.results.to_records())
    assert exposures == ["exposure", "exposure2"]


def test_each_run_metadata_lookup_finds_its_own_sidecar(
    mr_multi_run: pathlib.Path,
) -> None:
    """Both runs' sidecars sit beside the tables; lookup keys on the run id.

    The run id in a leaf's filename labels the run that wrote it; it is not a
    reader-side run filter. Metadata lookup remains keyed on the sidecar, so
    each of the coexisting runs is individually addressable while the rows
    read stays the union.
    """
    res = MrResults.from_run_root(str(mr_multi_run))

    run_a = res.metadata.get("run-a")
    run_b = res.metadata.get("run-b")
    assert run_a.run_id == "run-a"
    assert run_b.run_id == "run-b"
    assert run_a.analysis_specific.counts.estimates == 1
    assert run_b.analysis_specific.counts.estimates == 2
    assert len(list(res.metadata.to_records())) == 2

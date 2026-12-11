"""Round trip of the pheno-assoc reader over a written output tree.

`test_schema_alignment.py` pins the record type against the Rust schema,
`test_runs.py` drives real runs and reads only their sidecars, and
`test_run_metadata_fixtures.py` pins sidecar coercion; nothing reads **rows**
through `PhenoAssocResults` over the run-named leaf layout. Every
published leaf is named after the run that wrote it (``<run_id>-part-001.parquet``, the
id recorded in the ``pheno_assoc_run__`` sidecar), so a partition directory can
hold one leaf per run and the reader must treat every leaf as part of the
partition.

The fixture is written here rather than produced by running the CLI so this
stays a unit test -- no MKL, no binary, no S3. Its shape is copied from a real
run: ``sample_set_id=*/response_id=*/`` partitions (both keys in the path only,
matching the GWAS/WGR hive contract), one leaf per run per partition, and the
sidecar beside the partitions under ``metadata/``.

The sidecars are the Rust-written golden fixtures rather than hand-rolled JSON,
so metadata lookup is exercised against envelopes a real ``RunSession`` wrote.
"""

from __future__ import annotations

import io
import pathlib
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import empiroar.core._empiroar as _ext
from empiroar.results import PhenoAssocResults

FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "run_metadata"

# The golden sidecars' run ids: `fixture-completed` (6 result rows recorded)
# and `fixture-failed` (0 rows, status "failed") -- two distinct runs under
# one fixture root. Readers must union every leaf in this multi-leaf fixture
# independently of writer admission rules.
COMPLETED_RUN = "fixture-completed"
FAILED_RUN = "fixture-failed"


def _pheno_row(predictor_id: str) -> dict[str, object]:
    """One fitted pair row with every field the physical schema requires."""
    return {
        "predictor_id": predictor_id,
        "p_value": 0.01,
        "beta": 0.2,
        "standard_error": 0.08,
        "n_samples": 100,
        "n_response_cases": None,
        "n_response_controls": None,
        "test_type": "linear",
        "estimator": "ols",
        "response_type": "quantitative",
        "predictor_type": "quantitative",
        "odds_ratio": None,
        "test_statistic": 2.5,
        "fisher_p": None,
        "n_predictor_cases": None,
        "n_predictor_controls": None,
        "r_unadjusted": 0.3,
        "r2_unadjusted": 0.09,
        "p_unadjusted": 0.02,
        "r_adjusted": 0.25,
        "r2_adjusted": 0.0625,
        "p_adjusted": 0.03,
        "response_mean": 0.1,
        "response_sd": 1.0,
        "predictor_mean": 0.2,
        "predictor_sd": 1.0,
        "error_kind": None,
        "error_details": None,
    }


def _write_leaves(
    root: pathlib.Path,
    entries: list[tuple[str, str, str, list[dict[str, object]]]],
) -> None:
    """Write run-named leaves as the writer does.

    Args:
        root: The pheno-assoc output root (the ``--output`` directory).
        entries: ``(run_id, sample_set_id, response_id, rows)`` tuples; each
            becomes one ``{run_id}-part-001.parquet`` leaf under
            ``sample_set_id={set}/response_id={response}/`` with the partition
            columns dropped from the file body, as the writer does.
    """
    schema = pa.ipc.open_stream(
        io.BytesIO(_ext.pheno_assoc_results_schema_ipc())
    ).schema
    physical = pa.schema(
        [f for f in schema if f.name not in ("sample_set_id", "response_id")]
    )
    for run_id, sample_set, response, rows in entries:
        directory = root / f"sample_set_id={sample_set}" / f"response_id={response}"
        directory.mkdir(parents=True, exist_ok=True)
        columns = {
            field.name: pa.array([row.get(field.name) for row in rows], type=field.type)
            for field in physical
        }
        pq.write_table(
            pa.table(columns, schema=physical),
            directory / f"{run_id}-part-001.parquet",
        )


def _copy_sidecars(root: pathlib.Path, *run_ids: str) -> None:
    """Place the golden pheno-assoc sidecars for ``run_ids`` under ``metadata/``."""
    metadata = root / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    for run_id in run_ids:
        shutil.copy(
            FIXTURES / "pheno-assoc" / "metadata" / f"pheno_assoc_run__{run_id}.jsonl",
            metadata / f"pheno_assoc_run__{run_id}.jsonl",
        )


@pytest.fixture
def pheno_single_run(tmp_path: pathlib.Path) -> pathlib.Path:
    """One run's output: one leaf per partition, one sidecar at the root."""
    root = tmp_path / "pheno_out"
    _write_leaves(
        root,
        [
            (COMPLETED_RUN, "set1", "t2d", [_pheno_row("ldl")]),
            (COMPLETED_RUN, "set1", "bmi", [_pheno_row("ldl"), _pheno_row("hdl")]),
        ],
    )
    _copy_sidecars(root, COMPLETED_RUN)
    return root


@pytest.fixture
def pheno_multi_run(tmp_path: pathlib.Path) -> pathlib.Path:
    """Two runs' output under one root: one leaf per run id per partition.

    This multi-leaf fixture checks the reader union rule independently of
    writer admission. One sidecar per run lives under ``metadata/``, and
    readers union every leaf.
    """
    root = tmp_path / "pheno_out"
    _write_leaves(
        root,
        [
            (COMPLETED_RUN, "set1", "t2d", [_pheno_row("ldl")]),
            (FAILED_RUN, "set1", "t2d", [_pheno_row("hdl"), _pheno_row("whr")]),
            (FAILED_RUN, "set2", "t2d", [_pheno_row("ldl")]),
        ],
    )
    _copy_sidecars(root, COMPLETED_RUN, FAILED_RUN)
    return root


def test_reads_rows_and_recovers_the_partition_columns(
    pheno_single_run: pathlib.Path,
) -> None:
    """`sample_set_id` and `response_id` live only in the path."""
    res = PhenoAssocResults.from_path(str(pheno_single_run))

    assert res.results.count_rows() == 3
    rows = {
        (r.predictor_id, r.sample_set_id, r.response_id)
        for r in res.results.to_records()
    }
    assert rows == {
        ("ldl", "set1", "t2d"),
        ("ldl", "set1", "bmi"),
        ("hdl", "set1", "bmi"),
    }
    ldl = next(r for r in res.results.to_records() if r.response_id == "t2d")
    assert ldl.beta == pytest.approx(0.2)
    assert ldl.estimator == "ols"


def test_a_second_run_leaf_unions_into_the_row_count(
    pheno_multi_run: pathlib.Path,
) -> None:
    """A second run's leaf sits beside the first run's; readers union them.

    `set1/t2d` holds both runs' leaves (one row from the completed run, two
    from the failed run) and `set2/t2d` only the failed run's, for four rows
    in total across the root. The union is what a reader of the root sees --
    the leaf names label the runs, they do not filter them.
    """
    res = PhenoAssocResults.from_path(str(pheno_multi_run))

    assert res.results.count_rows() == 4
    predictors = sorted(r.predictor_id for r in res.results.to_records())
    assert predictors == ["hdl", "ldl", "ldl", "whr"]
    set_counts: dict[str, int] = {}
    for r in res.results.to_records():
        set_counts[r.sample_set_id] = set_counts.get(r.sample_set_id, 0) + 1
    assert set_counts == {"set1": 3, "set2": 1}


def test_each_run_metadata_lookup_finds_its_own_sidecar(
    pheno_multi_run: pathlib.Path,
) -> None:
    """Both runs' sidecars sit at the root; lookup keys on the run id.

    The typed payloads stay distinct per run even though the rows read is a
    union: the completed run recorded 3 predictors and 6 result rows, the
    failed run none.
    """
    res = PhenoAssocResults.from_path(str(pheno_multi_run))

    completed = res.metadata.get(COMPLETED_RUN)
    failed = res.metadata.get(FAILED_RUN)
    assert completed.run_id == COMPLETED_RUN
    assert failed.run_id == FAILED_RUN
    assert completed.status == "completed_with_failures"
    assert failed.status == "failed"
    assert completed.analysis_specific.n_predictors == 3
    assert failed.analysis_specific.n_predictors == 0
    assert completed.analysis_specific.total_results_count == 6
    assert failed.analysis_specific.total_results_count == 0
    assert len(list(res.metadata.to_records())) == 2

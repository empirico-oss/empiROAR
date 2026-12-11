"""Round trip of the meta reader over a written output tree.

`test_schema_alignment.py` pins the record type against the Rust schema and
`test_run_metadata_fixtures.py` pins sidecar coercion; neither reads **rows**
through `MetaResults`, and nothing covered the run-named leaf layout. Every
published leaf is named after the run that wrote it
(``<run_id>-part-001.parquet``, the id recorded in the
``meta_ivw_fe__``/``meta_ivw_re_dl__`` sidecar), so a partition directory can
hold one leaf per run and the reader must treat every leaf as part of the
partition.

The fixture is written here rather than produced by running the CLI so this
stays a unit test -- no MKL, no binary, no S3. Its shape is copied from a real
run: ``phenotype_id=*/chrom=*/`` partitions (meta pools across sample sets, so
there is no ``sample_set_id`` level), partition columns living in the path only,
and the sidecar beside the partitions under ``metadata/``.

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
from empiroar.results import MetaResults

FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "run_metadata"

# The golden sidecars' run ids: `fixture-completed` (status "ok", 1234 records)
# and `fixture-failed` (status "failed", 0 records) -- two distinct runs of the
# same aggregator under one fixture root. Readers must union every leaf in
# this multi-leaf fixture independently of writer admission rules.
COMPLETED_RUN = "fixture-completed"
FAILED_RUN = "fixture-failed"


def _meta_row(entity_id: str, position: int) -> dict[str, object]:
    """One pooled meta row with every field the physical schema requires."""
    return {
        "genetic_entity_id": entity_id,
        "position": position,
        "meta_method": "ivw_fe",
        "meta_beta": 0.5,
        "meta_se": 0.1,
        "meta_z": 5.0,
        "meta_p_value": 1e-7,
        "meta_q": 0.25,
        "meta_i2": 0.0,
        "n_studies": 2,
        "direction": "++",
        "cohorts_included": "pop1,pop2",
        "regression_types": "score",
        "consistent_test_type": True,
        "meta_mcc": 5,
        "meta_mac": 100,
        "n_samples_total": 200,
        "n_cases_total": 0,
        "n_controls_total": 0,
        "n_alt_alleles_total": 50,
        "n_ref_alleles_total": 150,
    }


def _write_leaves(
    root: pathlib.Path,
    entries: list[tuple[str, str, str, list[dict[str, object]]]],
) -> None:
    """Write run-named leaves as the writer does.

    Args:
        root: The meta output root (the ``--output`` directory).
        entries: ``(run_id, phenotype_id, chrom, rows)`` tuples; each becomes
            one ``{run_id}-part-001.parquet`` leaf under
            ``phenotype_id={phenotype}/chrom={chrom}/`` with the partition
            columns dropped from the file body, as the writer does.
    """
    schema = pa.ipc.open_stream(io.BytesIO(_ext.meta_results_schema_ipc())).schema
    physical = pa.schema([f for f in schema if f.name not in ("phenotype_id", "chrom")])
    for run_id, phenotype, chrom, rows in entries:
        directory = root / f"phenotype_id={phenotype}" / f"chrom={chrom}"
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
    """Place the golden IVW_FE sidecars for ``run_ids`` under ``metadata/``."""
    metadata = root / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    for run_id in run_ids:
        shutil.copy(
            FIXTURES / "meta-ivw-fe" / "metadata" / f"meta_ivw_fe__{run_id}.jsonl",
            metadata / f"meta_ivw_fe__{run_id}.jsonl",
        )


@pytest.fixture
def meta_single_run(tmp_path: pathlib.Path) -> pathlib.Path:
    """One run's output: one leaf per partition, one sidecar at the root."""
    root = tmp_path / "meta_out"
    _write_leaves(
        root,
        [
            (COMPLETED_RUN, "t2d", "chr1", [_meta_row("1:100:A:G", 100)]),
            (COMPLETED_RUN, "t2d", "chr2", [_meta_row("2:200:A:G", 200)]),
        ],
    )
    _copy_sidecars(root, COMPLETED_RUN)
    return root


@pytest.fixture
def meta_multi_run(tmp_path: pathlib.Path) -> pathlib.Path:
    """Two runs' output under one root: one leaf per run id per partition.

    This multi-leaf fixture checks the reader union rule independently of
    writer admission. One sidecar per run lives under ``metadata/``, and
    readers union every leaf.
    """
    root = tmp_path / "meta_out"
    _write_leaves(
        root,
        [
            (COMPLETED_RUN, "t2d", "chr1", [_meta_row("1:100:A:G", 100)]),
            (
                FAILED_RUN,
                "t2d",
                "chr1",
                [_meta_row("1:100:A:G", 100), _meta_row("1:150:A:G", 150)],
            ),
            (FAILED_RUN, "t2d", "chr2", [_meta_row("2:200:A:G", 200)]),
        ],
    )
    _copy_sidecars(root, COMPLETED_RUN, FAILED_RUN)
    return root


def test_reads_rows_and_recovers_the_partition_columns(
    meta_single_run: pathlib.Path,
) -> None:
    """`phenotype_id` and `chrom` live only in the path; recovery is the reader's job."""
    res = MetaResults.from_path(str(meta_single_run))

    assert res.results.count_rows() == 2
    # Partition order follows the dataset's file listing, which is not a
    # contract; key on the partition contents instead.
    assert sorted(
        (p["phenotype_id"], p["chrom"]) for p in res.results.partitions()
    ) == [("t2d", "chr1"), ("t2d", "chr2")]
    rows = {
        (r.genetic_entity_id, r.phenotype_id, r.chrom) for r in res.results.to_records()
    }
    assert rows == {
        ("1:100:A:G", "t2d", "chr1"),
        ("2:200:A:G", "t2d", "chr2"),
    }
    first = next(iter(res.results.to_records()))
    assert first.meta_beta == pytest.approx(0.5)
    assert first.n_studies == 2


def test_a_second_run_leaf_unions_into_the_row_count(
    meta_multi_run: pathlib.Path,
) -> None:
    """A second run's leaf sits beside the first run's; readers union them.

    `chr1` holds both runs' leaves (one row from the completed run, two from
    the failed run) and `chr2` only the failed run's, for four rows in total
    across the root. The union is what a reader of the root sees -- the leaf
    names label the runs, they do not filter them.
    """
    res = MetaResults.from_path(str(meta_multi_run))

    assert res.results.count_rows() == 4
    entities = sorted(r.genetic_entity_id for r in res.results.to_records())
    assert entities == ["1:100:A:G", "1:100:A:G", "1:150:A:G", "2:200:A:G"]
    chrom_counts: dict[str, int] = {}
    for r in res.results.to_records():
        chrom_counts[r.chrom] = chrom_counts.get(r.chrom, 0) + 1
    assert chrom_counts == {"chr1": 3, "chr2": 1}


def test_each_run_metadata_lookup_finds_its_own_sidecar(
    meta_multi_run: pathlib.Path,
) -> None:
    """Both runs' sidecars sit at the root; lookup keys on the run id.

    The typed payloads stay distinct per run even though the rows read is a
    union -- the completed run recorded 1234 rows and "ok", the failed run
    none and "failed".
    """
    res = MetaResults.from_path(str(meta_multi_run))

    completed = res.metadata.get(COMPLETED_RUN)
    failed = res.metadata.get(FAILED_RUN)
    assert completed.run_id == COMPLETED_RUN
    assert failed.run_id == FAILED_RUN
    assert completed.status == "ok"
    assert failed.status == "failed"
    assert completed.analysis_specific.n_meta_records == 1234
    assert failed.analysis_specific.n_meta_records == 0
    assert len(list(res.metadata.to_records())) == 2

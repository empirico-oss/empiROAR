"""Round trip of the WGR reader over offsets written before and after `trait_type`.

`WgrResults` reads every leaf with the explicit `wgr_schema_ipc` schema, so a
file written before the column existed (in-body `[sample_id, loco_offset]`)
arrives as a null-filled `trait_type` column rather than a missing one. The
fixture mixes both file shapes under one Hive root, laid out as `wgr` writes
it (`sample_set_id=*/chrom=*/phenotype_id=*/offsets-<uuid>.parquet`, partition
columns in the path only), so the test stays a unit test: no MKL, no binary.
"""

from __future__ import annotations

import pathlib
import uuid

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from empiroar.results import WgrResults, phenotypes

OLD = "written_before"
NEW = "binary_fit"
NULL_IN_COLUMN = "null_in_column"


def _write_leaf(
    root: pathlib.Path, phenotype_id: str, table: pa.Table, chrom: str = "chr1"
) -> None:
    directory = (
        root / "sample_set_id=EUR" / f"chrom={chrom}" / f"phenotype_id={phenotype_id}"
    )
    directory.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, directory / f"offsets-{uuid.uuid4()}.parquet")


def _old_leaf(sample_ids: list[str]) -> pa.Table:
    return pa.table(
        {
            "sample_id": pa.array(sample_ids, pa.string()),
            "loco_offset": pa.array([0.25] * len(sample_ids), pa.float64()),
        },
        schema=pa.schema(
            [
                pa.field("sample_id", pa.string(), nullable=False),
                pa.field("loco_offset", pa.float64(), nullable=False),
            ]
        ),
    )


def _new_leaf(sample_ids: list[str], trait_types: list[str | None]) -> pa.Table:
    return pa.table(
        {
            "sample_id": pa.array(sample_ids, pa.string()),
            "loco_offset": pa.array([0.5] * len(sample_ids), pa.float64()),
            "trait_type": pa.array(trait_types, pa.string()),
        },
        schema=pa.schema(
            [
                pa.field("sample_id", pa.string(), nullable=False),
                pa.field("loco_offset", pa.float64(), nullable=False),
                pa.field("trait_type", pa.string(), nullable=True),
            ]
        ),
    )


@pytest.fixture
def mixed_root(tmp_path: pathlib.Path) -> pathlib.Path:
    root = tmp_path / "wgr_out"
    _write_leaf(root, OLD, _old_leaf(["s1", "s2"]))
    _write_leaf(root, NEW, _new_leaf(["s1", "s2"], ["binary", "binary"]))
    _write_leaf(root, NULL_IN_COLUMN, _new_leaf(["s1", "s2"], ["quantitative", None]))
    return root


def test_old_and_new_offsets_read_through_one_reader(mixed_root: pathlib.Path) -> None:
    records = list(WgrResults.from_path(str(mixed_root)).results.to_records())

    by_key = {(r.phenotype_id, r.sample_id): r for r in records}
    assert len(records) == len(by_key) == 6
    assert by_key[(OLD, "s1")].trait_type is None
    assert by_key[(OLD, "s2")].trait_type is None
    assert by_key[(OLD, "s1")].loco_offset == pytest.approx(0.25)
    assert by_key[(NEW, "s1")].trait_type == "binary"
    assert by_key[(NEW, "s2")].trait_type == "binary"
    assert by_key[(NULL_IN_COLUMN, "s1")].trait_type == "quantitative"
    assert by_key[(NULL_IN_COLUMN, "s2")].trait_type is None
    assert {(r.sample_set_id, r.chrom) for r in records} == {("EUR", "chr1")}


def test_a_filter_selecting_only_old_offsets_still_yields_the_column(
    mixed_root: pathlib.Path,
) -> None:
    """With only pre-change files scanned, the explicit schema still supplies the column."""
    selected = WgrResults.from_path(str(mixed_root)).results.filter(phenotypes(OLD))

    records = list(selected.to_records())
    assert [r.trait_type for r in records] == [None, None]
    assert {r.phenotype_id for r in records} == {OLD}

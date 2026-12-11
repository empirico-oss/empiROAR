"""``SusiexResults.credible_sets`` reads the per-sample-set list columns the Rust
writer declares, and ``wide=True`` spreads them into one column per sample set."""

from __future__ import annotations

import pathlib

import pyarrow
import pytest
import pyarrow.parquet as pq
from empiroar.core import _empiroar as _ext
from empiroar.results.location import ipc_bytes_to_schema
from empiroar.results.results import SusiexResults


def _write_credible_sets(
    root: pathlib.Path, *, rows: dict[str, list[object]] | None = None
) -> None:
    schema = ipc_bytes_to_schema(_ext.finemap_susiex_schema_ipc("credible_sets"))
    in_file = pyarrow.schema([f for f in schema if f.name != "phenotype_id"])
    written = rows or {
        "region_id": ["1:100-200", "1:100-200"],
        "cs_id": [1, 2],
        "cs_length": [3, 11],
        "purity": [0.97, 0.81],
        "max_pip_variant_id": ["1:150:A:G", "1:170:C:T"],
        "max_pip_position": [150, 170],
        "max_pip": [0.71, 0.38],
        "min_p_value": [1e-20, 1e-9],
        "n_sig": [5, 5],
        "sample_set_ids": [["EUR", "AFR"], ["EUR", "AFR"]],
        "posthoc_prob": [[0.999, 0.995], [0.98, None]],
        "ancestry_min_p_value": [[1e-20, 1e-8], [1e-9, 1.0]],
        "lead_beta": [[0.18, 0.16], [0.06, None]],
        "lead_standard_error": [[0.01, 0.02], [0.01, None]],
        "lead_p_value": [[1e-20, 1e-8], [1e-9, None]],
        "lead_aaf": [[0.17, 0.29], [0.07, None]],
    }
    out = root / "credible_sets" / "phenotype_id=ldl"
    out.mkdir(parents=True)
    pq.write_table(pyarrow.table(written, schema=in_file), out / "part-0000.parquet")


def _credible_set_rows(**overrides: list[object]) -> dict[str, list[object]]:
    rows: dict[str, list[object]] = {
        "region_id": ["1:100-200"],
        "cs_id": [1],
        "cs_length": [3],
        "purity": [0.97],
        "max_pip_variant_id": ["1:150:A:G"],
        "max_pip_position": [150],
        "max_pip": [0.71],
        "min_p_value": [1e-20],
        "n_sig": [5],
        "sample_set_ids": [["EUR"]],
        "posthoc_prob": [[0.999]],
        "ancestry_min_p_value": [[1e-20]],
        "lead_beta": [[0.18]],
        "lead_standard_error": [[0.01]],
        "lead_p_value": [[1e-20]],
        "lead_aaf": [[0.17]],
    }
    rows.update(overrides)
    return rows


def test_credible_sets_keep_aligned_ancestry_lists(tmp_path: pathlib.Path) -> None:
    _write_credible_sets(tmp_path)
    cs = SusiexResults.from_path(str(tmp_path)).credible_sets()
    assert cs.num_rows == 2
    assert cs.column("sample_set_ids").to_pylist() == [["EUR", "AFR"]] * 2
    assert cs.column("posthoc_prob").to_pylist() == [[0.999, 0.995], [0.98, None]]


def test_wide_credible_sets_have_one_column_per_sample_set(
    tmp_path: pathlib.Path,
) -> None:
    _write_credible_sets(tmp_path)
    cs = SusiexResults.from_path(str(tmp_path)).credible_sets(wide=True)
    assert "sample_set_ids" not in cs.column_names
    assert "posthoc_prob" not in cs.column_names
    assert cs.column("posthoc_prob_EUR").to_pylist() == [0.999, 0.98]
    assert cs.column("posthoc_prob_AFR").to_pylist() == [0.995, None]
    assert cs.column("lead_beta_AFR").to_pylist() == [0.16, None]
    assert cs.column("ancestry_min_p_value_AFR").to_pylist() == [1e-8, 1.0]
    assert cs.column("max_pip").to_pylist() == [0.71, 0.38]


def test_wide_credible_sets_null_a_short_ancestry_list(tmp_path: pathlib.Path) -> None:
    _write_credible_sets(
        tmp_path,
        rows=_credible_set_rows(
            sample_set_ids=[["EUR", "AFR"]],
            posthoc_prob=[[0.999]],
        ),
    )
    cs = SusiexResults.from_path(str(tmp_path)).credible_sets(wide=True)
    assert cs.column("posthoc_prob_EUR").to_pylist() == [0.999]
    assert cs.column("posthoc_prob_AFR").to_pylist() == [None]


def test_wide_credible_sets_allow_an_empty_sample_set_list(
    tmp_path: pathlib.Path,
) -> None:
    _write_credible_sets(tmp_path, rows=_credible_set_rows(sample_set_ids=[[]]))
    cs = SusiexResults.from_path(str(tmp_path)).credible_sets(wide=True)
    assert "posthoc_prob" not in cs.column_names
    assert cs.num_rows == 1


def test_wide_credible_sets_null_ids_a_row_does_not_have(
    tmp_path: pathlib.Path,
) -> None:
    _write_credible_sets(
        tmp_path,
        rows=_credible_set_rows(
            region_id=["1:100-200", "1:100-200"],
            cs_id=[1, 2],
            cs_length=[3, 11],
            purity=[0.97, 0.81],
            max_pip_variant_id=["1:150:A:G", "1:170:C:T"],
            max_pip_position=[150, 170],
            max_pip=[0.71, 0.38],
            min_p_value=[1e-20, 1e-9],
            n_sig=[5, 5],
            sample_set_ids=[["EUR"], ["AFR"]],
            posthoc_prob=[[0.999], [0.98]],
            ancestry_min_p_value=[[1e-20], [1e-8]],
            lead_beta=[[0.18], [0.16]],
            lead_standard_error=[[0.01], [0.02]],
            lead_p_value=[[1e-20], [1e-8]],
            lead_aaf=[[0.17], [0.29]],
        ),
    )
    cs = SusiexResults.from_path(str(tmp_path)).credible_sets(wide=True)
    assert cs.column("posthoc_prob_EUR").to_pylist() == [0.999, None]
    assert cs.column("posthoc_prob_AFR").to_pylist() == [None, 0.98]


def test_wide_credible_sets_keep_a_hyphenated_sample_set_id(
    tmp_path: pathlib.Path,
) -> None:
    _write_credible_sets(
        tmp_path, rows=_credible_set_rows(sample_set_ids=[["AFR-AMR"]])
    )
    cs = SusiexResults.from_path(str(tmp_path)).credible_sets(wide=True)
    assert cs.column("lead_beta_AFR-AMR").to_pylist() == [0.18]
    assert cs.column("posthoc_prob_AFR-AMR").to_pylist() == [0.999]


def test_wide_credible_sets_reject_an_id_outside_the_partition_charset(
    tmp_path: pathlib.Path,
) -> None:
    _write_credible_sets(tmp_path, rows=_credible_set_rows(sample_set_ids=[["EU R"]]))
    with pytest.raises(ValueError, match="EU R"):
        SusiexResults.from_path(str(tmp_path)).credible_sets(wide=True)

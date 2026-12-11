"""GWAS output-schema resolution from sidecars and parquet footers."""

from __future__ import annotations

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from empiroar.results.exceptions import EmpiroarSchemaMismatchError
from empiroar.results.gwas_output_schema import resolve_gwas_schema
from empiroar.results.results import GwasResults


def _canonical() -> pa.Schema:
    return pa.schema(
        [
            pa.field("genetic_entity_id", pa.string()),
            pa.field("phenotype_id", pa.string()),
            pa.field("sample_set_id", pa.string()),
            pa.field("chrom", pa.string()),
            pa.field("position", pa.uint32()),
            pa.field("p_value", pa.float64()),
            pa.field("beta", pa.float32()),
        ]
    )


def _sidecar(run_id: str, columns: list[str] | None) -> tuple[str, dict[str, object]]:
    parameters: dict[str, object] = {}
    if columns is not None:
        parameters["output_columns"] = columns
    return (
        run_id,
        {"analysis_specific": {"parameters": parameters}},
    )


def test_subset_sidecar_projects_the_canonical_schema() -> None:
    columns = ["genetic_entity_id", "position", "p_value"]
    resolved = resolve_gwas_schema(
        _canonical(),
        [_sidecar("r1", columns)],
        lambda: None,
        root="/out",
    )
    assert resolved.names == columns


def test_absent_output_columns_keeps_the_canonical_schema() -> None:
    resolved = resolve_gwas_schema(
        _canonical(),
        [_sidecar("r1", None)],
        lambda: None,
        root="/out",
    )
    assert resolved.equals(_canonical())


def test_mixed_sidecars_name_the_runs() -> None:
    with pytest.raises(EmpiroarSchemaMismatchError, match="r1") as exc:
        resolve_gwas_schema(
            _canonical(),
            [_sidecar("r1", ["genetic_entity_id", "position"]), _sidecar("r2", None)],
            lambda: None,
            root="/out",
        )
    assert "r2" in str(exc.value)
    assert "mixes output schemas" in str(exc.value)


def test_unknown_recorded_name_asks_for_an_upgrade() -> None:
    with pytest.raises(EmpiroarSchemaMismatchError, match="newer empiroar"):
        resolve_gwas_schema(
            _canonical(),
            [_sidecar("r1", ["genetic_entity_id", "not_a_column"])],
            lambda: None,
            root="/out",
        )


def test_no_sidecar_falls_back_to_the_footer(tmp_path) -> None:
    path = tmp_path / "sample_set_id=EUR" / "data.parquet"
    path.parent.mkdir()
    table = pa.table(
        {
            "genetic_entity_id": ["chr1:1:A:G"],
            "position": pa.array([1], type=pa.uint32()),
            "p_value": [0.5],
        }
    )
    pq.write_table(table, path)

    results = GwasResults.from_path(str(tmp_path))
    assert results.results._engine.schema.names == [
        "genetic_entity_id",
        "position",
        "p_value",
        "sample_set_id",
    ]


def test_gwas_results_uses_the_sidecar_projection(tmp_path) -> None:
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    columns = [
        "genetic_entity_id",
        "phenotype_id",
        "sample_set_id",
        "chrom",
        "position",
        "p_value",
    ]
    document = {
        "run_id": "subset1",
        "analysis_specific": {"parameters": {"output_columns": columns}},
    }
    (metadata / "gwas_run__subset1.jsonl").write_text(json.dumps(document) + "\n")

    results = GwasResults.from_path(str(tmp_path))
    assert results.results._engine.schema.names == columns

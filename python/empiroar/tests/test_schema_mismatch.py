"""Tests that schema mismatch raises EmpiroarSchemaMismatchError (not raw PyArrow errors)."""

from __future__ import annotations

import pathlib
import tempfile

import pyarrow
import pyarrow.parquet as pq
import pytest

import empiroar.core._empiroar as _ext
from empiroar.results.engines.arrow import ArrowParquetResultsEngine
from empiroar.results.exceptions import EmpiroarSchemaMismatchError
from empiroar.results.location import ipc_bytes_to_schema, result_location_from_path


def _write_parquet_with_wrong_type(dir_path: pathlib.Path) -> None:
    """Write a parquet file where p_value column exists but as string instead of float64."""
    schema = ipc_bytes_to_schema(_ext.gwas_results_schema_ipc())
    wrong_type_fields = []
    for i in range(len(schema)):
        field = schema.field(i)
        if field.name == "p_value":
            wrong_type_fields.append(pyarrow.field("p_value", pyarrow.string()))
        else:
            wrong_type_fields.append(field)
    wrong_schema = pyarrow.schema(wrong_type_fields)
    arrays = []
    for field in wrong_schema:
        if field.name == "p_value":
            arrays.append(pyarrow.array(["not_a_float"], type=pyarrow.string()))
        elif pyarrow.types.is_floating(field.type):
            arrays.append(pyarrow.array([None], type=field.type))
        elif pyarrow.types.is_integer(field.type):
            arrays.append(pyarrow.array([0], type=field.type))
        elif pyarrow.types.is_boolean(field.type):
            arrays.append(pyarrow.array([None], type=field.type))
        else:
            arrays.append(pyarrow.array(["x"], type=field.type))
    table = pyarrow.Table.from_arrays(arrays, schema=wrong_schema)
    pq.write_table(table, str(dir_path / "data.parquet"))


class TestSchemaMismatch:
    def test_wrong_column_type_raises_schema_mismatch_error(self) -> None:
        schema = ipc_bytes_to_schema(_ext.gwas_results_schema_ipc())
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            _write_parquet_with_wrong_type(tmp)
            loc = result_location_from_path(
                tmpdir, schema_ipc=_ext.gwas_results_schema_ipc()
            )
            engine = ArrowParquetResultsEngine(storage=loc.storage, schema=schema)
            with pytest.raises(EmpiroarSchemaMismatchError):
                engine.to_arrow_table(filter=None, sort=None)

    def test_correct_schema_does_not_raise(
        self, iter1_gwas_fixture: pathlib.Path
    ) -> None:
        schema = ipc_bytes_to_schema(_ext.gwas_results_schema_ipc())
        loc = result_location_from_path(
            str(iter1_gwas_fixture), schema_ipc=_ext.gwas_results_schema_ipc()
        )
        engine = ArrowParquetResultsEngine(storage=loc.storage, schema=schema)
        table = engine.to_arrow_table(filter=None, sort=None)
        assert table.num_rows == 18

    def test_wrong_column_type_raises_schema_mismatch_on_batches(self) -> None:
        schema = ipc_bytes_to_schema(_ext.gwas_results_schema_ipc())
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            _write_parquet_with_wrong_type(tmp)
            loc = result_location_from_path(
                tmpdir, schema_ipc=_ext.gwas_results_schema_ipc()
            )
            engine = ArrowParquetResultsEngine(storage=loc.storage, schema=schema)
            with pytest.raises(EmpiroarSchemaMismatchError, match="schema"):
                list(engine.to_arrow_batches(None, batch_size=1024))

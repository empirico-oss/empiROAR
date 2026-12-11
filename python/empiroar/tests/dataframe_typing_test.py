"""Pyright-checked typing regression tests for the dataframe conversions.

A static suite: ``pytest`` collects this module but only runs the trivial
import test below; ``just py-pyright`` evaluates the ``assert_type`` calls and
fails on any mismatch. It pins the argument-dependent return type of
``to_polars`` on every source (``Literal[True]`` / default -> ``LazyFrame``,
``Literal[False]`` -> ``DataFrame``, runtime ``bool`` -> the union), which a
runtime test cannot observe.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import assert_type

import pandas as pd
import polars as pl
import pyarrow as pa
from pyspark.sql import DataFrame as SparkDataFrame

from empiroar.results import (
    GenomicInterval,
    GwasResultRecord,
    GwasRunMetadata,
    RoarDataset,
    RoarDatasetSummary,
    RoarVariantRecord,
)
from empiroar.results.accessors.metadata import MetadataAccessor
from empiroar.results.accessors.results import ResultsAccessor
from empiroar.results.records.results import ResultSet


def check_results_accessor(accessor: ResultsAccessor[GwasResultRecord], flag: bool):
    assert_type(accessor.to_pandas(), pd.DataFrame)
    assert_type(accessor.to_pandas(limit=5, split_blocks=True), pd.DataFrame)
    assert_type(accessor.to_polars(), pl.LazyFrame)
    assert_type(accessor.to_polars(lazy=True), pl.LazyFrame)
    assert_type(accessor.to_polars(10, lazy=True, rechunk=False), pl.LazyFrame)
    assert_type(accessor.to_polars(lazy=False), pl.DataFrame)
    assert_type(accessor.to_polars(limit=3, lazy=False), pl.DataFrame)
    assert_type(accessor.to_polars(lazy=flag), pl.LazyFrame | pl.DataFrame)
    assert_type(accessor.to_pyspark(), SparkDataFrame)
    assert_type(accessor.sort("p_value").to_polars(), pl.LazyFrame)


def check_metadata_accessor(accessor: MetadataAccessor[GwasRunMetadata], flag: bool):
    assert_type(accessor.to_pandas(), pd.DataFrame)
    assert_type(accessor.to_polars(), pl.LazyFrame)
    assert_type(accessor.to_polars(lazy=False), pl.DataFrame)
    assert_type(accessor.to_polars(lazy=flag), pl.LazyFrame | pl.DataFrame)


def check_result_set(result_set: ResultSet[GwasResultRecord], flag: bool):
    assert_type(result_set.to_pandas(limit=2), pd.DataFrame)
    assert_type(result_set.to_polars(), pl.LazyFrame)
    assert_type(result_set.to_polars(lazy=False), pl.DataFrame)
    assert_type(result_set.to_polars(lazy=flag), pl.LazyFrame | pl.DataFrame)


def check_roar_dataset(dataset: RoarDataset, flag: bool) -> None:
    view = dataset.variants.subset([GenomicInterval("2", end=50)]).sort("pos")
    assert_type(dataset.summary, RoarDatasetSummary | None)
    assert_type(view.to_records(), Iterator[RoarVariantRecord])
    assert_type(view.to_arrow(columns=["pos"]), pa.Table)
    assert_type(
        view.iter_batches(batch_size=100, columns=["ref"]), Iterator[pa.RecordBatch]
    )
    assert_type(view.to_pandas(columns=["pos"], split_blocks=True), pd.DataFrame)
    assert_type(view.to_polars(columns=["pos"], rechunk=False), pl.LazyFrame)
    assert_type(view.to_polars(columns=["pos"], lazy=False), pl.DataFrame)
    assert_type(view.to_polars(columns=["pos"], lazy=flag), pl.LazyFrame | pl.DataFrame)
    assert_type(view.to_pyspark(columns=["pos"]), SparkDataFrame)


def test_module_imports() -> None:
    assert callable(check_results_accessor)

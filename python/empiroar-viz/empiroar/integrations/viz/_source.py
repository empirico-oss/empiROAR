"""Stream only the columns a plot needs out of an empiroar result source."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TypeAlias, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pds

from empiroar.integrations.viz._columns import PlotColumns
from empiroar.results.integration_protocols import (
    SupportsArrowDatasetHandoff,
    SupportsArrowMaterialization,
)

PlotSource: TypeAlias = SupportsArrowDatasetHandoff | SupportsArrowMaterialization

_SMALLEST_POSITIVE_DOUBLE = 5e-324
_MAX_LISTED_GROUP_VALUES = 10


@dataclass(frozen=True, slots=True)
class PlotBatch:
    """One batch of plot inputs, restricted to rows with a finite p-value.

    ``neg_log10_p`` is always populated; the other fields are ``None`` unless
    the scan was asked for them.
    """

    neg_log10_p: np.ndarray
    aaf: np.ndarray | None = None
    chrom: pa.DictionaryArray | None = None
    position: np.ndarray | None = None
    variant_id: pa.Array | None = None


class PlotScan:
    """One plot's read of a result source.

    Resolves the plot columns from the source schema, streams projected
    batches, counts rows without a usable p-value, and refuses a source that
    spans more than one phenotype / sample set.
    """

    def __init__(self, source: PlotSource, p_column: str | None = None) -> None:
        if isinstance(source, SupportsArrowDatasetHandoff):
            handoff = source._empiroar_dataset_handoff_for_integrations()
            self._reader: _DatasetReader | _TableReader = _DatasetReader(
                handoff.dataset, handoff.filter
            )
        else:
            self._reader = _TableReader(source._empiroar_arrow_table_for_integrations())
        self.columns = PlotColumns.infer(self._reader.schema, p_column)
        self.n_missing_p = 0
        self.n_variants = 0
        self._group_values: dict[str, set[str | None]] = {
            key: set() for key in self.columns.group_keys
        }

    @property
    def group(self) -> dict[str, str | None]:
        """The single value of each group key seen by the scan so far."""
        return {
            key: next(iter(values))
            for key, values in self._group_values.items()
            if values
        }

    def batches(
        self,
        *,
        with_aaf: bool = False,
        with_location: bool = False,
    ) -> Iterator[PlotBatch]:
        """Stream plot batches.

        Args:
            with_aaf: Include the allele-frequency column.
            with_location: Include chromosome, position and variant id.

        Raises:
            ValueError: If the source spans several groups or has no usable rows.
        """
        cols = self.columns
        wanted = cols.qq_columns(with_aaf=with_aaf)
        if with_location:
            wanted += cols.manhattan_columns()
        projection = list(dict.fromkeys([*wanted, *cols.group_keys]))
        for batch in self._reader.batches(projection):
            if batch.num_rows == 0:
                continue
            self._observe_groups(batch)
            p_value = _float_numpy(batch.column(cols.p_value))
            valid = np.isfinite(p_value)
            n_valid = int(valid.sum())
            self.n_missing_p += batch.num_rows - n_valid
            if n_valid == 0:
                continue
            self.n_variants += n_valid
            if n_valid < batch.num_rows:
                batch = batch.filter(pa.array(valid))
                p_value = p_value[valid]
            yield PlotBatch(
                neg_log10_p=self._neg_log10_p(batch, p_value),
                aaf=_float_numpy(batch.column(cols.aaf))
                if with_aaf and cols.aaf
                else None,
                chrom=_dictionary(batch.column(cols.chrom)) if with_location else None,
                position=batch.column(cols.position).to_numpy(zero_copy_only=False)
                if with_location
                else None,
                variant_id=batch.column(cols.variant_id) if with_location else None,
            )
        if self.n_variants == 0:
            raise ValueError(
                f"source has no rows with a finite {cols.p_value!r} "
                f"({self.n_missing_p} rows without one)"
            )

    def _neg_log10_p(self, batch: pa.RecordBatch, p_value: np.ndarray) -> np.ndarray:
        from_p = -np.log10(np.maximum(p_value, _SMALLEST_POSITIVE_DOUBLE))
        if self.columns.neg_log10_p is None:
            return from_p
        stored = _float_numpy(batch.column(self.columns.neg_log10_p))
        return np.where(np.isfinite(stored), stored, from_p)

    def _observe_groups(self, batch: pa.RecordBatch) -> None:
        for key, seen in self._group_values.items():
            seen.update(pc.unique(batch.column(key)).to_pylist())
            if len(seen) > 1:
                listed = sorted(str(value) for value in seen)[:_MAX_LISTED_GROUP_VALUES]
                raise ValueError(
                    f"a plot covers one phenotype in one sample set, but the source "
                    f"spans several values of {key!r} (at least {listed}); narrow it "
                    "first, for example "
                    "results.filter(phenotypes('...') & sample_sets('...'))"
                )


@dataclass(frozen=True, slots=True)
class _DatasetReader:
    dataset: pds.Dataset
    filter: pds.Expression | None

    @property
    def schema(self) -> pa.Schema:
        return self.dataset.schema

    def batches(self, columns: list[str]) -> Iterator[pa.RecordBatch]:
        return iter(self.dataset.to_batches(columns=columns, filter=self.filter))


@dataclass(frozen=True, slots=True)
class _TableReader:
    table: pa.Table

    @property
    def schema(self) -> pa.Schema:
        return self.table.schema

    def batches(self, columns: list[str]) -> Iterator[pa.RecordBatch]:
        return iter(self.table.select(columns).to_batches())


def _float_numpy(array: pa.Array | pa.ChunkedArray) -> np.ndarray:
    return np.asarray(
        array.cast(pa.float64()).to_numpy(zero_copy_only=False), dtype=np.float64
    )


def _dictionary(array: pa.Array) -> pa.DictionaryArray:
    encoded = (
        array if pa.types.is_dictionary(array.type) else pc.dictionary_encode(array)
    )
    return cast(pa.DictionaryArray, encoded)

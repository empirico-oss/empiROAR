"""Wall-time and drawn-point bounds at biobank scale (10M variants)."""

from __future__ import annotations

import time

import numpy as np
import pyarrow as pa
import pytest

from empiroar.integrations.viz.manhattan import manhattan_plot
from empiroar.integrations.viz.qq import qq_plot

N_VARIANTS = 10_000_000


class _TableSource:
    def __init__(self, table: pa.Table) -> None:
        self._table = table

    def _empiroar_arrow_table_for_integrations(
        self, limit: int | None = None
    ) -> pa.Table:
        return self._table


@pytest.fixture(scope="module")
def ten_million_variants() -> _TableSource:
    rng = np.random.default_rng(0)
    p_value = rng.uniform(size=N_VARIANTS)
    chrom_index = rng.integers(0, 22, size=N_VARIANTS).astype(np.int32)
    chroms = pa.DictionaryArray.from_arrays(
        pa.array(chrom_index), pa.array([f"chr{i + 1}" for i in range(22)])
    )
    table = pa.table(
        {
            "genetic_entity_id": pa.array(
                np.char.add("v", np.arange(N_VARIANTS).astype(str))
            ),
            "phenotype_id": pa.DictionaryArray.from_arrays(
                pa.array(np.zeros(N_VARIANTS, dtype=np.int32)), pa.array(["phen1"])
            ),
            "sample_set_id": pa.DictionaryArray.from_arrays(
                pa.array(np.zeros(N_VARIANTS, dtype=np.int32)), pa.array(["EUR"])
            ),
            "chrom": chroms,
            "position": pa.array(
                rng.integers(1, 250_000_000, size=N_VARIANTS), pa.uint32()
            ),
            "p_value": pa.array(p_value),
            "neg_log10_p_value": pa.array(-np.log10(p_value)),
            "aaf": pa.array(rng.uniform(0.0, 1.0, size=N_VARIANTS), pa.float32()),
        }
    )
    return _TableSource(table)


@pytest.mark.integration
def test_qq_plot_scales_to_ten_million_variants(
    ten_million_variants: _TableSource,
) -> None:
    start = time.perf_counter()
    plot = qq_plot(ten_million_variants, maf_bins=(0.01, 0.05))
    elapsed = time.perf_counter() - start
    assert plot.n_variants == N_VARIANTS
    # The p < 1e-3 tail (~10k points per draw) dominates; the bulk adds ~1k per series.
    assert plot.n_points_drawn < 20_000
    assert plot.lambdas.lambda_gc() == pytest.approx(1.0, abs=0.01)
    assert elapsed < 30.0


@pytest.mark.integration
def test_manhattan_plot_scales_to_ten_million_variants(
    ten_million_variants: _TableSource,
) -> None:
    start = time.perf_counter()
    plot = manhattan_plot(ten_million_variants)
    elapsed = time.perf_counter() - start
    assert plot.n_variants == N_VARIANTS
    assert plot.n_points_drawn < 250_000
    assert elapsed < 30.0

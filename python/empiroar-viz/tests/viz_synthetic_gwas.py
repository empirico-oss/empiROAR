"""Synthetic GWAS result tables and Hive datasets for the plotting tests."""

from __future__ import annotations

import pathlib
from collections.abc import Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import chi2

from empiroar.results import GwasResults

CHROM_LENGTH = 50_000_000


def null_neg_log10_p(
    rng: np.random.Generator, n: int, inflation: float = 1.0
) -> np.ndarray:
    """-log10 p of ``n`` null tests whose 1-df chi-square is scaled by ``inflation``."""
    statistic = chi2.isf(rng.uniform(size=n), 1) * inflation
    return -np.log10(np.maximum(chi2.sf(statistic, 1), 5e-324))


def synthetic_gwas_table(
    n: int,
    *,
    phenotype: str = "phen1",
    sample_set: str = "EUR",
    n_chroms: int = 22,
    inflation: float = 1.0,
    signals: Sequence[tuple[str, int, float]] = (),
    n_missing_p: int = 0,
    seed: int = 0,
) -> pa.Table:
    """GWAS rows spread over ``chr1..chrN`` with optional association peaks.

    Each signal ``(chrom, position, peak_neg_log10_p)`` adds 21 variants whose
    -log10 p decays away from ``position``.
    """
    rng = np.random.default_rng(seed)
    chrom_index = rng.integers(0, n_chroms, size=n)
    chroms = np.array([f"chr{i + 1}" for i in range(n_chroms)])[chrom_index]
    positions = rng.integers(1, CHROM_LENGTH, size=n)
    nlp = null_neg_log10_p(rng, n, inflation)
    aaf = rng.uniform(0.0002, 0.9998, size=n)

    peak_chroms, peak_positions, peak_nlp = [], [], []
    for chrom, position, peak in signals:
        for step in range(-10, 11):
            peak_chroms.append(chrom)
            peak_positions.append(position + step * 5_000)
            peak_nlp.append(peak * (1.0 - abs(step) / 12.0))
    chroms = np.concatenate([chroms, np.array(peak_chroms, dtype=chroms.dtype)])
    positions = np.concatenate([positions, np.array(peak_positions, dtype=np.int64)])
    nlp = np.concatenate([nlp, np.array(peak_nlp, dtype=np.float64)])
    aaf = np.concatenate([aaf, rng.uniform(0.05, 0.5, size=len(peak_nlp))])

    p_value = 10.0**-nlp
    total = nlp.size
    valid = np.ones(total, dtype=bool)
    valid[rng.choice(total, size=n_missing_p, replace=False)] = False
    ids = [f"{c}:{p}:A:G" for c, p in zip(chroms, positions)]
    return pa.table(
        {
            "genetic_entity_id": pa.array(ids, pa.string()),
            "phenotype_id": pa.array([phenotype] * total, pa.string()),
            "sample_set_id": pa.array([sample_set] * total, pa.string()),
            "chrom": pa.array(chroms, pa.string()),
            "position": pa.array(positions, pa.uint32()),
            "p_value": pa.array(p_value, pa.float64(), mask=~valid),
            "neg_log10_p_value": pa.array(nlp, pa.float64(), mask=~valid),
            "aaf": pa.array(aaf, pa.float32()),
        }
    )


def write_gwas_dataset(root: pathlib.Path, *tables: pa.Table) -> pathlib.Path:
    """Write tables as the Hive layout ``GwasResults.from_path`` reads."""
    schema = GwasResults.get_schema()
    for table in tables:
        cast = table.cast(
            pa.schema([schema.field(name) for name in table.schema.names])
        )
        pq.write_to_dataset(
            cast,
            root_path=str(root),
            partition_cols=["phenotype_id", "chrom", "sample_set_id"],
            existing_data_behavior="overwrite_or_ignore",
        )
    return root

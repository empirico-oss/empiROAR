from __future__ import annotations

import pathlib

import matplotlib
import pytest

from viz_synthetic_gwas import synthetic_gwas_table, write_gwas_dataset

matplotlib.use("Agg")

SIGNALS = (
    ("chr2", 20_000_000, 14.0),
    ("chr2", 20_400_000, 10.0),
    ("chr7", 30_000_000, 9.0),
)


@pytest.fixture(scope="session")
def gwas_dataset(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """Two phenotypes in one sample set; ``phen1`` carries known peaks and nulls."""
    return write_gwas_dataset(
        tmp_path_factory.mktemp("plot_gwas"),
        synthetic_gwas_table(60_000, signals=SIGNALS, n_missing_p=250, seed=3),
        synthetic_gwas_table(5_000, phenotype="phen2", seed=4),
    )

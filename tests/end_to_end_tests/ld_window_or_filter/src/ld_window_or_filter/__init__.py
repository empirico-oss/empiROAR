"""PLINK-oracle validation of empiroar `ld` OR-combined r2/D' window filtering.

The package builds a small, missing-free biallelic PLINK dataset and builds a
*composite* (r2, D') reference for every in-window pair — the estimator family
empiroar implements. r² comes from PLINK 2.0 `--r2-unphased` (the composite
dosage-correlation r², an external orthogonal check that matches empiroar to
~1e-6); D' comes from an independent NumPy composite (Weir) reproduction, since
PLINK has no composite D' output (`--r2-unphased` emits no D, and `--r2-phased`
emits the *phased/EM* D', a different statistic). It then converts the dataset to
a roar dataset, runs `empiroar ld` under several threshold configurations, and
asserts that (a) the emitted pair set equals the OR predicate applied to the
composite references and (b) empiroar's per-pair r²/D' match those references.
"""

from __future__ import annotations

from ld_window_or_filter.fixture import FixturePaths, write_plink_fixture
from ld_window_or_filter.oracle import (
    OraclePair,
    build_oracle_pairs,
    composite_r2_dprime,
    expected_pairs,
    load_empiroar_metrics,
    load_empiroar_pairs,
    run_empiroar_ld,
)

__all__ = [
    "FixturePaths",
    "OraclePair",
    "build_oracle_pairs",
    "composite_r2_dprime",
    "expected_pairs",
    "load_empiroar_metrics",
    "load_empiroar_pairs",
    "run_empiroar_ld",
    "write_plink_fixture",
]

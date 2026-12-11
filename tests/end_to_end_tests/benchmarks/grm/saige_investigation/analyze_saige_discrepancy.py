#!/usr/bin/env python3
"""Reproduce the SAIGE-vs-empiroar discrepancy analysis (see SAIGE_DISCREPANCY.md).

Given the fixed-marker VCF (empiroar export) and a SAIGE fixed sparse GRM, this
shows that SAIGE's off-diagonals are reproduced to float32 precision by SAIGE's
own recipe — rounded missing-genotype imputation to round(2p) followed by
recomputing the allele frequency on the filled genotypes — whereas the exact
VanRaden mean-imputation (empiroar/GCTA/oracle) differs by ~1e-3. It also lists
the gross diagonal outliers, which are a separate, sample-specific SAIGE
artifact (they include samples with zero missing calls).

Usage:
  analyze_saige_discrepancy.py --vcf geno_fixed2k.vcf \
      --saige-prefix <run>/conditions/saige-fixed2k/sparseGRM [--subset 400]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_grm import _pair_key, load_saige_mtx  # noqa: E402
from reference_grm import read_vcf_dosages  # noqa: E402


def _standardized(dosage: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (oracle mean-impute Z, SAIGE round-impute+refreq Z), both (m, n)."""
    m, n = dosage.shape
    missing = np.isnan(dosage)
    ncall = (~missing).sum(axis=1)
    p = np.nansum(dosage, axis=1) / (2 * ncall)
    two_p = 2 * p
    sd = np.sqrt(2 * p * (1 - p))

    # empiroar / oracle: mean-impute (standardized missing -> 0), pre-imputation p.
    z_oracle = dosage - two_p[:, None]
    z_oracle[missing] = 0.0
    z_oracle /= sd[:, None]

    # SAIGE: hard-impute each missing to round(2p), recompute p on filled data.
    d_saige = dosage.copy()
    fill = np.round(two_p)
    for i in range(m):
        d_saige[i, missing[i]] = fill[i]
    p2 = d_saige.sum(axis=1) / (2 * n)
    sd2 = np.sqrt(2 * p2 * (1 - p2))
    z_saige = (d_saige - 2 * p2[:, None]) / sd2[:, None]
    return z_oracle, z_saige


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vcf", required=True, help="fixed-marker VCF (empiroar convert --to vcf)")
    ap.add_argument("--saige-prefix", required=True, help="SAIGE fixed sparse GRM prefix")
    ap.add_argument("--subset", type=int, default=400, help="sample subset for the O(n^2) off-diagonal check")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ids, dosage = read_vcf_dosages(args.vcf)
    m, n = dosage.shape
    z_oracle, z_saige = _standardized(dosage)

    sai_e, sai_d = load_saige_mtx(args.saige_prefix)

    # ---- off-diagonal: which recipe reproduces SAIGE? ----
    rng = np.random.default_rng(args.seed)
    idx = np.sort(rng.choice(n, min(args.subset, n), replace=False))
    g_oracle = (z_oracle[:, idx].T @ z_oracle[:, idx]) / m
    g_saige = (z_saige[:, idx].T @ z_saige[:, idx]) / m
    d_model, d_oracle = [], []
    for a in range(len(idx)):
        for b in range(a):
            key = _pair_key(ids[idx[a]], ids[idx[b]])
            if key in sai_e:
                sv = sai_e[key]
                d_model.append(abs(g_saige[a, b] - sv))
                d_oracle.append(abs(g_oracle[a, b] - sv))
    d_model = np.array(d_model)
    d_oracle = np.array(d_oracle)
    print(f"shared off-diagonal pairs (subset={len(idx)}): {len(d_model)}")
    if len(d_model):
        print(f"|SAIGE - SAIGE-recipe(round-impute+refreq)| : max {d_model.max():.2e}  mean {d_model.mean():.2e}")
        print(f"|SAIGE - oracle(mean-impute)|               : max {d_oracle.max():.2e}  mean {d_oracle.mean():.2e}")
        if d_model.max() < 1e-5 <= d_oracle.max():
            print("=> SAIGE off-diagonals match the round-impute+refreq recipe to float32 precision.")

    # ---- diagonal: gross outliers are sample-specific, not imputation ----
    diag_oracle = (z_oracle**2).sum(axis=0) / m
    idpos = {s: i for i, s in enumerate(ids)}
    rows = []
    for sid, v in sai_d.items():
        if sid in idpos:
            rows.append((abs(v - diag_oracle[idpos[sid]]), sid, diag_oracle[idpos[sid]], v))
    rows.sort(reverse=True)
    missing_per = np.isnan(dosage).sum(axis=0)
    print("\nworst diagonal (self-relatedness) samples:")
    print("  |Δ|      id         oracle   saige    n_missing")
    for d, sid, ov, sv in rows[:6]:
        print(f"  {d:.4f}  {sid:<10} {ov:.4f}  {sv:.4f}   {missing_per[idpos[sid]]}")
    print("\nNote: gross diagonal outliers include samples with zero missing calls, so they are a")
    print("SAIGE-specific self-relatedness artifact (not imputation) and do not affect who-is-related.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

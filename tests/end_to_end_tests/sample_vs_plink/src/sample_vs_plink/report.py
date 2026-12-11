"""Standalone report: run both samplers on one panel and print the comparison.

Usage (from the package directory):

    uv run python -m sample_vs_plink.report --count 2000 --seed 7

Prints per-method exact/approx counts, per-chromosome proportionality
(chi-square vs the panel), MAF KS-tests (vs the panel and empiroar-vs-PLINK),
and the observed-vs-chance overlap. Intended for humans; the pytest suite
asserts the same quantities.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from sample_vs_plink import fixture as F
from sample_vs_plink import oracle as O
from sample_vs_plink import stats as S


def _fmt_counts(d: dict[str, int]) -> str:
    return ", ".join(f"{k}={v}" for k, v in sorted(d.items()))


def run(count: int, seed: int, fraction: float | None) -> int:
    plink2 = O.find_plink2()
    empiroar = O.find_empiroar()

    with tempfile.TemporaryDirectory(prefix="sample_vs_plink_") as tmp:
        work = Path(tmp)
        print(f"workspace: {work}")
        fx = F.write_fixture(work / "fixture")
        panel = set(fx.variant_ids)
        print(
            f"panel: {len(panel)} variants across "
            f"{_fmt_counts(fx.chrom_sizes)}\n"
        )

        roar = work / "panel.roar"
        O.convert_plink_to_roar(empiroar, fx.prefix, roar)

        # ---- exact-count mode -------------------------------------------------
        plink_ids = O.plink_thin_count(plink2, fx.prefix, work, count=count, seed=seed)
        emp_ids = O.empiroar_sample_count(empiroar, roar, work, count=count, seed=seed)

        print(f"== count mode (N={count}, seed={seed}) ==")
        print(f"  PLINK    kept {len(plink_ids)}")
        print(f"  empiroar kept {len(emp_ids)}")

        for label, ids in (("PLINK", plink_ids), ("empiroar", emp_ids)):
            chi = S.chrom_proportionality(ids, fx.chrom_sizes, fx.chrom_of)
            ks = S.maf_ks(ids, fx.maf_of)
            print(
                f"  [{label}] per-chrom {_fmt_counts(chi.observed)} "
                f"chi2={chi.chi2:.2f} p={chi.pvalue:.3f} "
                f"| MAF-vs-panel KS D={ks.statistic:.4f} p={ks.pvalue:.3f}"
            )

        ks_cross = S.maf_ks(emp_ids, fx.maf_of, reference=plink_ids)
        ov = S.overlap_vs_chance(plink_ids, emp_ids, len(panel))
        print(
            f"  empiroar-vs-PLINK MAF KS D={ks_cross.statistic:.4f} "
            f"p={ks_cross.pvalue:.3f}"
        )
        print(
            f"  overlap {ov.observed} (chance {ov.expected:.1f} +/- {ov.std:.1f}, "
            f"z={ov.zscore:+.2f})\n"
        )

        # ---- fraction mode ----------------------------------------------------
        if fraction is not None:
            p_ids = O.plink_thin_fraction(plink2, fx.prefix, work, prob=fraction, seed=seed)
            e_ids = O.empiroar_sample_fraction(empiroar, roar, work, prob=fraction, seed=seed)
            print(f"== fraction mode (p={fraction}, seed={seed}) ==")
            print(
                f"  PLINK    kept {len(p_ids)} "
                f"(rate {len(p_ids) / len(panel):.4f})"
            )
            print(
                f"  empiroar kept {len(e_ids)} "
                f"(rate {len(e_ids) / len(panel):.4f})"
            )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--fraction", type=float, default=0.25)
    args = ap.parse_args()
    return run(args.count, args.seed, args.fraction)


if __name__ == "__main__":
    raise SystemExit(main())

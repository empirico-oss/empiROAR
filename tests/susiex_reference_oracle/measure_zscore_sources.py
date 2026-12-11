#!/usr/bin/env python3
"""How far `beta / se` is from the p-value's z on binary-trait GWAS rows.

`finemap-susiex --zscore-source` chooses the z statistic SuSiEx sees:
`beta-se` (SuSiEx parity) or `signed-p` (beta's sign, magnitude
`|Phi^-1(p / 2)|`). In other tools' output a corrected binary row can carry
a Firth or SPA p next to an uncorrected beta and SE, and then the two
disagree. empiroar GWAS writes p-matched rows instead: an SPA row's headline
beta is `sgn(U) * sqrt(chi_square) * SE`, and a Firth row's SE is the LRT
width `|beta| / sqrt(chi_square)`. This checks that claim on data.

It simulates a low-prevalence binary trait with rare variants, runs GWAS
under each `--binary-correction`, and reports per regression type how the
two z values differ. It then fine-maps one region under both z sources to
show whether any difference reaches the credible sets. Fisher's-exact rows
are the exception by construction (their SE is the 2x2 log-odds-ratio SE,
not the exact test's), and are reported when the simulation produces any.

    python tests/susiex_reference_oracle/measure_zscore_sources.py \
      --empiroar target/release/empiroar
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from collections import defaultdict
from statistics import NormalDist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pyarrow.dataset as ds  # noqa: E402

from susiex_oracle.cases import Params  # noqa: E402
from susiex_oracle.cohort import CohortSpec, Locus, Population, write_cohort  # noqa: E402
from susiex_oracle.port import convert, finemap, gwas  # noqa: E402

SPEC = CohortSpec(
    populations=(
        Population("EUR", 4000, switch_rate=0.02),
        Population("AFR", 2500, switch_rate=0.08),
    ),
    loci=(Locus(1_000_000, 400, causal=(80, 200, 320)),),
    seed=4242,
    effect_sd=0.25,
    prevalence=0.05,
    tags_per_causal=3,
    ancestral_range=(0.002, 0.3),
    freq_floor=0.001,
)
CORRECTIONS = ("firth", "spa", "none")
NORMAL = NormalDist()


def abs_z(p: float) -> float:
    return -NORMAL.inv_cdf(max(p / 2.0, sys.float_info.min))


def rows(root: str, sample_set: str) -> list[dict]:
    path = os.path.join(root, f"sample_set_id={sample_set}", "phenotype_id=binary")
    columns = [
        "regression_type",
        "beta",
        "standard_error",
        "p_value",
        "aaf",
        "n_samples",
        *CELLS,
    ]
    return ds.dataset(path, format="parquet").to_table(columns=columns).to_pylist()


CELLS = ("n_alt_cases", "n_alt_controls", "n_ref_cases", "n_ref_controls")


def log_or_se(record: dict) -> float | None:
    """The SE the fine-mapper's reader gives a Fisher's-exact row.

    Woolf's log-odds-ratio SE, with 0.5 added to every cell when any is zero,
    as `empiroar_core::contingency::log_or_se`.
    """
    cells = [float(record[c] or 0) for c in CELLS]
    if not any(cells):
        return None
    if 0.0 in cells:
        cells = [c + 0.5 for c in cells]
    return math.sqrt(sum(1.0 / c for c in cells))


def disagreement(records: list[dict]) -> dict[str, dict]:
    by_type: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r in records:
        beta, se, p = r["beta"], r["standard_error"], r["p_value"]
        if se is None and r["regression_type"] == "FisherExact":
            se = log_or_se(r)
        if (
            beta is None
            or se is None
            or p is None
            or se <= 0
            or not math.isfinite(beta / se)
        ):
            continue
        by_type[r["regression_type"]].append((abs(beta / se), abs_z(p)))
    out = {}
    for kind, pairs in sorted(by_type.items()):
        a = np.array(pairs)
        delta = np.abs(a[:, 0] - a[:, 1])
        strong = a[:, 1] >= abs_z(1e-3)
        ratio = a[strong, 0] / a[strong, 1]
        out[kind] = {
            "rows": len(pairs),
            "median_abs_dz": float(np.median(delta)),
            "p95_abs_dz": float(np.quantile(delta, 0.95)),
            "max_abs_dz": float(delta.max()),
            "rows_p_lt_1e-3": int(strong.sum()),
            "ratio_min_p_lt_1e-3": float(ratio.min()) if ratio.size else math.nan,
            "ratio_max_p_lt_1e-3": float(ratio.max()) if ratio.size else math.nan,
        }
    return out


def credible_sets(run) -> list[tuple[str, int, tuple[str, ...]]]:
    members = defaultdict(set)
    for r in run.table("cs_variants"):
        members[r["cs_id"]].add(r["variant_id"])
    return [
        (r["max_pip_variant_id"], r["cs_length"], tuple(sorted(members[r["cs_id"]])))
        for r in sorted(run.table("credible_sets"), key=lambda r: r["cs_id"])
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--empiroar", required=True)
    parser.add_argument("--work")
    parser.add_argument("--json")
    args = parser.parse_args()

    work = args.work or tempfile.mkdtemp(prefix="susiex-zsource-")
    cohort = write_cohort(SPEC, work)
    roar = convert(args.empiroar, cohort, work)
    region = SPEC.loci[0].region
    report: dict = {"spec": {"prevalence": SPEC.prevalence}, "corrections": {}}

    print("| correction | sample set | regression type | rows | median \\|dz\\| | p95 \\|dz\\| "
          "| max \\|dz\\| | rows p<1e-3 | \\|z_bse\\|/\\|z_p\\| range at p<1e-3 |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|---|")
    for correction in CORRECTIONS:
        root = gwas(
            args.empiroar, cohort, roar, os.path.join(work, f"gwas_{correction}"),
            ("--binary-correction", correction),
        )  # fmt: skip
        entry: dict = {"disagreement": {}, "finemap": {}}
        for sample_set in cohort.sample_files:
            stats = disagreement(rows(root, sample_set))
            entry["disagreement"][sample_set] = stats
            for kind, s in stats.items():
                print(
                    f"| {correction} | {sample_set} | {kind} | {s['rows']} | "
                    f"{s['median_abs_dz']:.3g} | {s['p95_abs_dz']:.3g} | {s['max_abs_dz']:.3g} | "
                    f"{s['rows_p_lt_1e-3']} | {s['ratio_min_p_lt_1e-3']:.3f}-"
                    f"{s['ratio_max_p_lt_1e-3']:.3f} |"
                )
        for source in ("beta-se", "signed-p"):
            run = finemap(
                args.empiroar, cohort, roar, root,
                os.path.join(work, f"fm_{correction}_{source}"), "binary", [region],
                [*Params().port_flags(), "--zscore-source", source],
            )  # fmt: skip
            entry["finemap"][source] = credible_sets(run)
        report["corrections"][correction] = entry

    print(
        "\n| correction | credible sets (beta-se) | credible sets (signed-p) | identical |"
    )
    print("|---|---|---|---|")
    for correction, entry in report["corrections"].items():
        a, b = entry["finemap"]["beta-se"], entry["finemap"]["signed-p"]

        def render(sets):
            return "; ".join(f"{lead} ({n})" for lead, n, _ in sets) or "none"

        print(f"| {correction} | {render(a)} | {render(b)} | {a == b} |")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=2, default=list)
    return 0


if __name__ == "__main__":
    sys.exit(main())

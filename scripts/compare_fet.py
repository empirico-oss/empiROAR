#!/usr/bin/env python3
"""Compare scipy.stats.fisher_exact with empiroar's fast Fisher's Exact Test.

This is a faithful Python port of `fast_fisher_exact_p_value` from
`crates/empiroar-regression/src/fisher_exact.rs` (Lanczos lgamma + two-tailed
sum-of-tables). It sanity-checks the Rust implementation against scipy.

Usage:
    python3 scripts/compare_fet.py \\
        --n-alt-cases 12 --n-alt-controls 4 \\
        --n-ref-cases 206940 --n-ref-controls 85182

Short flags also work:
    python3 scripts/compare_fet.py --ac 12 --aC 4 --rc 206940 --rC 85182

Or four positional ints in the order:
    n_alt_cases n_alt_controls n_ref_cases n_ref_controls

    python3 scripts/compare_fet.py 12 4 206940 85182
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Faithful port of crates/empiroar-regression/src/fisher_exact.rs
# ---------------------------------------------------------------------------

def _lgamma_empiroar(z: int) -> float:
    """Lanczos log-gamma matching the coefficients used in crates/empiroar-regression/src/fisher_exact.rs.

    The Rust version takes an i32; we accept Python ints. The published
    final subtract term `5.58106146679532777` is preserved verbatim so the
    two implementations agree bit-for-bit (within f64 rounding).
    """
    x = 0.1659470187408462e-06 / (z + 7)
    x += 0.9934937113930748e-05 / (z + 6)
    x -= 0.1385710331296526 / (z + 5)
    x += 12.50734324009056 / (z + 4)
    x -= 176.6150291498386 / (z + 3)
    x += 771.3234287757674 / (z + 2)
    x -= 1259.139216722289 / (z + 1)
    x += 676.5203681218835 / z
    x += 0.9999999999995183
    return math.log(x) - 5.58106146679532777 - z + (z - 0.5) * math.log(z + 6.5)


def _mln_test2t(a: int, ab: int, ac: int, abcd: int) -> float:
    """Negative log of the two-tailed Fisher exact p-value.

    Direct port of `mln_test2t` from crates/empiroar-regression/src/fisher_exact.rs. Uses the "sum of
    table probabilities <= observed" definition (Fisher's classical
    two-tailed convention, same as scipy).
    """
    if a < 0 or a > ab or a > ac or ab + ac > abcd + a or abcd < 0:
        raise ValueError("Invalid contingency table")

    a_min = max(0, ab + ac - abcd)
    a_max = min(ab, ac)
    if a_min == a_max:
        return 0.0

    p0 = (
        _lgamma_empiroar(ab + 1)
        + _lgamma_empiroar(ac + 1)
        + _lgamma_empiroar(abcd - ac + 1)
        + _lgamma_empiroar(abcd - ab + 1)
        - _lgamma_empiroar(abcd + 1)
    )
    pa = (
        _lgamma_empiroar(a + 1)
        + _lgamma_empiroar(ab - a + 1)
        + _lgamma_empiroar(ac - a + 1)
        + _lgamma_empiroar(abcd - ab - ac + a + 1)
    )

    st = 1.0
    if ab * ac < a * abcd:
        # walk down from a-1 to a_min
        for i in range(a - 1, a_min - 1, -1):
            pi = (
                _lgamma_empiroar(i + 1)
                + _lgamma_empiroar(ab - i + 1)
                + _lgamma_empiroar(ac - i + 1)
                + _lgamma_empiroar(abcd - ab - ac + i + 1)
            )
            if pi < pa:
                continue
            st_new = st + math.exp(pa - pi)
            if st_new == st:
                break
            st = st_new
        for i in range(a + 1, a_max + 1):
            pi = (
                _lgamma_empiroar(i + 1)
                + _lgamma_empiroar(ab - i + 1)
                + _lgamma_empiroar(ac - i + 1)
                + _lgamma_empiroar(abcd - ab - ac + i + 1)
            )
            st_new = st + math.exp(pa - pi)
            if st_new == st:
                break
            st = st_new
    else:
        for i in range(a, a_min - 1, -1):
            pi = (
                _lgamma_empiroar(i + 1)
                + _lgamma_empiroar(ab - i + 1)
                + _lgamma_empiroar(ac - i + 1)
                + _lgamma_empiroar(abcd - ab - ac + i + 1)
            )
            st_new = st + math.exp(pa - pi)
            if st_new == st:
                break
            st = st_new
        start = max(a + 1, (ab * ac) // abcd)
        for i in range(start, a_max + 1):
            pi = (
                _lgamma_empiroar(i + 1)
                + _lgamma_empiroar(ab - i + 1)
                + _lgamma_empiroar(ac - i + 1)
                + _lgamma_empiroar(abcd - ab - ac + i + 1)
            )
            if pi < pa:
                continue
            st_new = st + math.exp(pa - pi)
            if st_new == st:
                break
            st = st_new

    return max(pa - p0 - math.log(st), 0.0)


def empiroar_fisher_exact_p_value(a: int, b: int, c: int, d: int) -> float:
    """Equivalent of `fast_fisher_exact_p_value(a, b, c, d)` in crates/empiroar-regression/src/fisher_exact.rs.

    Layout (matches the GWAS score path's call, which passes
    `(n_alt_cases, n_ref_cases, n_alt_controls, n_ref_controls)`):

                  cases     controls
        allele 0:   a          c
        allele 1:   b          d
    """
    return math.exp(-_mln_test2t(a, a + b, a + c, a + b + c + d))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Counts:
    n_alt_cases: int
    n_alt_controls: int
    n_ref_cases: int
    n_ref_controls: int


def _parse_args(argv: list[str]) -> Counts:
    parser = argparse.ArgumentParser(
        description=(
            "Compare scipy.stats.fisher_exact with empiroar's "
            "fast_fisher_exact_p_value (Python port of crates/empiroar-regression/src/fisher_exact.rs)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--n-alt-cases", "--ac", type=int, dest="n_alt_cases",
        help="alt allele count in cases",
    )
    parser.add_argument(
        "--n-alt-controls", "--aC", type=int, dest="n_alt_controls",
        help="alt allele count in controls",
    )
    parser.add_argument(
        "--n-ref-cases", "--rc", type=int, dest="n_ref_cases",
        help="ref allele count in cases",
    )
    parser.add_argument(
        "--n-ref-controls", "--rC", type=int, dest="n_ref_controls",
        help="ref allele count in controls",
    )
    parser.add_argument(
        "positional", nargs="*", type=int,
        help=(
            "Positional alternative: 4 ints in order "
            "n_alt_cases n_alt_controls n_ref_cases n_ref_controls"
        ),
    )
    args = parser.parse_args(argv)

    flag_values = [
        args.n_alt_cases, args.n_alt_controls,
        args.n_ref_cases, args.n_ref_controls,
    ]
    used_flags = sum(v is not None for v in flag_values)

    if args.positional and used_flags:
        parser.error("Use either positional args or --n-* flags, not both.")

    if args.positional:
        if len(args.positional) != 4:
            parser.error(
                "Need exactly 4 positional ints: "
                "n_alt_cases n_alt_controls n_ref_cases n_ref_controls"
            )
        n_alt_cases, n_alt_controls, n_ref_cases, n_ref_controls = args.positional
    elif used_flags == 4:
        n_alt_cases, n_alt_controls, n_ref_cases, n_ref_controls = flag_values
    else:
        parser.error("Provide all four counts (via flags or positional args).")

    for name, value in (
        ("n_alt_cases", n_alt_cases),
        ("n_alt_controls", n_alt_controls),
        ("n_ref_cases", n_ref_cases),
        ("n_ref_controls", n_ref_controls),
    ):
        if value < 0:
            parser.error(f"{name} must be non-negative (got {value})")

    return Counts(
        n_alt_cases=n_alt_cases,
        n_alt_controls=n_alt_controls,
        n_ref_cases=n_ref_cases,
        n_ref_controls=n_ref_controls,
    )


def main(argv: list[str] | None = None) -> int:
    counts = _parse_args(sys.argv[1:] if argv is None else argv)

    # 2x2 layout used by both implementations:
    #                cases               controls
    #  alt allele :  n_alt_cases (a)     n_alt_controls (c)
    #  ref allele :  n_ref_cases (b)     n_ref_controls (d)
    a = counts.n_alt_cases
    b = counts.n_ref_cases
    c = counts.n_alt_controls
    d = counts.n_ref_controls

    print("Contingency table (rows = allele, cols = phenotype):")
    print(f"            cases       controls")
    print(f"  alt :   {a:>9}   {c:>9}")
    print(f"  ref :   {b:>9}   {d:>9}")
    print()

    odds_ratio = (a * d) / (b * c) if b * c else float("inf")
    print(f"sample odds ratio = (a*d)/(b*c) = ({a}*{d})/({b}*{c}) = {odds_ratio:.6f}")
    print()

    # ---- empiroar (Rust port) ----
    p_empiroar = empiroar_fisher_exact_p_value(a, b, c, d)
    print(f"empiroar fast_fisher_exact_p_value : p = {p_empiroar:.6e}")

    # ---- scipy ----
    try:
        from scipy.stats import fisher_exact  # type: ignore
    except ImportError:
        print("scipy not installed; skipping scipy.stats.fisher_exact")
        return 0

    table = [[a, c], [b, d]]
    res_two = fisher_exact(table, alternative="two-sided")
    res_g = fisher_exact(table, alternative="greater")
    res_l = fisher_exact(table, alternative="less")

    # scipy >=1.10 returns SignificanceResult; older returns tuple
    p_two = getattr(res_two, "pvalue", res_two[1])
    or_two = getattr(res_two, "statistic", res_two[0])
    p_g = getattr(res_g, "pvalue", res_g[1])
    p_l = getattr(res_l, "pvalue", res_l[1])

    print(f"scipy.stats.fisher_exact two-sided  : p = {p_two:.6e}  (OR = {or_two:.6f})")
    print(f"scipy.stats.fisher_exact greater    : p = {p_g:.6e}")
    print(f"scipy.stats.fisher_exact less       : p = {p_l:.6e}")

    if p_two > 0:
        rel = abs(p_empiroar - p_two) / p_two
        print()
        print(f"|empiroar - scipy(two-sided)| / scipy = {rel:.3e}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

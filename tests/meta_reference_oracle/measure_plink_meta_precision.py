#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Assert the PLINK 1.9 ``--meta-analysis`` behaviour the meta oracle relies on.

``crates/empiroar-gwas/src/meta/plink_oracle_tests.rs`` and
``plink_oracle_binary_tests.rs`` compare empiroar with text PLINK printed, and
with PLINK doubles recovered from extra runs. Each check below runs the binary
on constructed inputs and asserts one observed fact those gates depend on:

- ``output_format``: header and row layout, ``%7.4f`` / ``%7.2f`` / ``%.4g``,
  ``NA`` for ``k = 1`` heterogeneity, ``N`` counts the cohorts present,
  ``-0.0000`` for tiny negatives, BETA widens instead of switching to an
  exponent.
- ``double_parse``: BETA is parsed as the correctly rounded double, including
  long and halfway decimal strings.
- ``readback``: with BETA and SE scaled by ``2**60`` the printed BETA and
  BETA(R) determine PLINK's doubles, identically at ``2**64``; P, P(R), Q and I
  do not change; the fixed effect is ``sum(b*w) * (1/sum(w))`` bit for bit, and a
  single-cohort row's BETA is that cohort's beta unchanged; the
  unscaled BETA text is consistent with the recovered double under the
  tie-window rule.
- ``tie_window``: below ``1e5`` the 4-decimal printer prints a value
  ``4e-14 * 10**(d-1)`` from a 5th-decimal midpoint (``d`` integer digits) as
  the midpoint rounded half to even, and a value ``1e-13 * 10**(d-1)`` from it
  correctly rounded; from ``1e5`` it is correctly rounded. Offsets between the
  two were not probed. Checked for BETA and OR.
- ``p_formula``: P and P(R) are ``%.4g`` of ``erfc(|z|/sqrt 2)`` with ``z`` the
  exact pooled ``beta * sqrt(sum w)``, over a sweep of single-cohort ``z`` and
  heterogeneous variants (``tau2 > 0``), skipping values within ``1e-9`` of a
  4-digit rounding boundary.
- ``p_underflow``: P is printed into the subnormal range and is exactly ``0``
  from ``z = 37.65``.
- ``probe_se``: adding a probe cohort of known beta and SE recovers PLINK's
  fixed-effect weight sum within the derived bound.
- ``binary_ln_or``: binary mode pools ``ln(OR)`` exactly as ``logscale`` pools
  BETA, and as ``+ qt`` pools the same numbers.

Usage::

    uv run tests/meta_reference_oracle/measure_plink_meta_precision.py [--plink PATH] [--allow-skip]
"""

from __future__ import annotations

import argparse
import math
import random
import struct
import sys
from collections.abc import Callable, Sequence
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import plink_meta as pm

getcontext().prec = 120
U = 2.0**-53
SCALE = 60
QT = ["qt", "report-all"]


class CheckFailed(AssertionError):
    pass


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailed(message)


def qt_rows(variants: dict[str, Sequence[tuple[Fraction, Fraction]]], scale: int = 0):
    """Cohort file texts for ``variants``; cohort ``i`` holds each variant's ``i``-th input."""
    width = max(len(v) for v in variants.values())
    cohorts: list[list[str]] = [[] for _ in range(width)]
    for j, (snp, inputs) in enumerate(variants.items()):
        for c, (b, s) in enumerate(inputs):
            row = pm.AssocRow(
                snp,
                1,
                100 + j,
                pm.scaled_decimal(b, scale),
                pm.scaled_decimal(s, scale),
            )
            cohorts[c].append(row.line(float(b), float(s)))
    return [pm.assoc_text(pm.QT_HEADER, rows) for rows in cohorts]


def round_dyadic(x: float, bits: int = 20) -> Fraction:
    """``x`` rounded to a ``bits``-bit mantissa, exact in ``f32``."""
    if x == 0.0:
        return Fraction(0)
    m, e = math.frexp(x)
    return Fraction(round(m * (1 << bits))) * Fraction(2) ** (e - bits)


def log_uniform(rng: random.Random, low: float, high: float) -> float:
    return math.exp(rng.uniform(math.log(low), math.log(high)))


def exact_pool(inputs, tau2=Fraction(0)) -> tuple[Fraction, Fraction]:
    w = [1 / (s * s + tau2) for _, s in inputs]
    total = sum(w, Fraction(0))
    return sum((wi * b for wi, (b, _) in zip(w, inputs)), Fraction(0)) / total, total


def exact_dl(inputs) -> Fraction:
    return exact_pool(inputs, _tau2(inputs))[0]


def ulps(a: float, b: float) -> int:
    def ordered(x: float) -> int:
        bits = struct.unpack("<q", struct.pack("<d", x))[0]
        return bits if bits >= 0 else -(bits & 0x7FFFFFFFFFFFFFFF)

    return abs(ordered(a) - ordered(b))


# --- checks --------------------------------------------------------------------


def check_output_format(plink: str) -> str:
    f = Fraction
    variants = {
        "two": [(f(1, 2), f(1, 4)), (f(1, 8), f(1, 4))],
        "three": [(f(1, 4), f(1, 8)), (f(3, 8), f(1, 4)), (f(1, 16), f(1, 2))],
        "single": [(f(314573, 1 << 20), f(1, 8))],
        "tinyneg": [(-f(1, 1 << 20), f(1))],
        "wide": [(f(123456789) + f(1, 2), f(1))],
        "same": [(f(5, 16), f(1, 8)), (f(5, 16), f(1, 4))],
    }
    singles = {"single", "tinyneg", "wide"}
    cohorts = qt_rows({k: v for k, v in variants.items()})
    # Single-cohort variants are only in cohort 1; PLINK needs two input files.
    run = pm.run_meta(plink, cohorts, QT)
    lines = run.text.splitlines()
    expect(lines[0] == pm.META_HEADER_QT, f"header {lines[0]!r}")
    expect(len(lines) == 1 + len(variants), f"{len(lines) - 1} rows")
    by_snp = {line.split()[2]: line for line in lines[1:]}
    for j, (snp, inputs) in enumerate(variants.items()):
        k = len(inputs)
        fe, total = exact_pool(inputs)
        re, total_re = exact_pool(inputs, _tau2(inputs))
        p = math.erfc(abs(float(fe)) * math.sqrt(float(total)) / math.sqrt(2))
        p_r = math.erfc(abs(float(re)) * math.sqrt(float(total_re)) / math.sqrt(2))
        if k == 1:
            q_text, i_text = "NA", "NA"
        else:
            q = float(
                sum(
                    ((b - fe) ** 2 / (s * s) for b, s in inputs),
                    Fraction(0),
                )
            )
            q_p = _chi2_sf(q, k - 1)
            i2 = max(0.0, (q - (k - 1)) / q) * 100 if q > 0 else 0.0
            q_text, i_text = format(q_p, ".4f"), format(i2, ".2f")
        expected = (
            f"{1:>4} {100 + j:>11} {snp:>14} {'A':>3} {'G':>3} {k:>3} "
            f"{pm.format_p(p):>11} {pm.format_p(p_r):>11} "
            f"{float(fe):>7.4f} {float(re):>7.4f} {q_text:>7} {i_text:>7}"
        )
        expect(
            by_snp[snp] == expected,
            f"{snp}:\n plink    {by_snp[snp]!r}\n expected {expected!r}",
        )
    expect(by_snp["tinyneg"].split()[8] == "-0.0000", "tiny negative BETA")
    expect(by_snp["wide"].split()[8] == "123456789.5000", "wide BETA")
    expect(singles <= set(by_snp), "report-all keeps k = 1 rows")
    return f"{len(variants)} rows byte-identical to the rendered format"


def _tau2(inputs) -> Fraction:
    if len(inputs) == 1:
        return Fraction(0)
    fe, total = exact_pool(inputs)
    w = [1 / (s * s) for _, s in inputs]
    q = sum((wi * (b - fe) ** 2 for wi, (b, _) in zip(w, inputs)), Fraction(0))
    c = total - sum((wi * wi for wi in w), Fraction(0)) / total
    return max(Fraction(0), (q - (len(inputs) - 1)) / c)


def _chi2_sf(q: float, df: int) -> float:
    if df == 1:
        return math.erfc(math.sqrt(q / 2))
    if df == 2:
        return math.exp(-q / 2)
    raise ValueError("format check uses df <= 2")


def check_double_parse(plink: str) -> str:
    scale = 100
    strings = [
        "1.3",
        "0.1",
        "-0.7000000000000000666133814775094",
        "1.00000000000000011102230246251565404236316680908203125",
        "1.0000000000000001110223024625156540423631668090820312500001",
        "1.00000000000000033306690738754696212708950042724609375",
        "0.000000059604644775390625",
        "0.0000000596046447753906250000000000000001",
        "0.12345678901234567890123456789",
        "2.718281828459045235360287471352662497757",
    ]
    rows = []
    for i, s in enumerate(strings):
        text = format(Decimal(s) * (Decimal(2) ** scale), "f")
        rows.append(
            pm.AssocRow(
                f"s{i}", 1, 10 + i, text, pm.scaled_decimal(Fraction(1), scale)
            ).line(float(s), 1.0)
        )
    dummy = [pm.AssocRow("zz", 22, 1, "1", "1").line(1.0, 1.0)]
    run = pm.run_meta(
        plink,
        [pm.assoc_text(pm.QT_HEADER, rows), pm.assoc_text(pm.QT_HEADER, dummy)],
        QT,
    )
    for i, s in enumerate(strings):
        got = pm.readback(run.rows[f"s{i}"]["BETA"], scale)
        expect(
            got == float(s),
            f"{s}: PLINK read {got!r}, correctly rounded is {float(s)!r}",
        )
    return f"{len(strings)} decimal strings read as the correctly rounded double"


def random_variants(
    rng: random.Random, n: int
) -> dict[str, list[tuple[Fraction, Fraction]]]:
    """``k`` in 1..5; odd variants heterogeneous (spread four median SEs)."""
    out = {}
    for i in range(n):
        k = rng.randint(1, 5)
        mu = rng.choice([-1, 1]) * rng.uniform(0.01, 0.1)
        ses = [round_dyadic(log_uniform(rng, 0.005, 0.1)) for _ in range(k)]
        tau = 4 * float(sorted(ses)[k // 2]) if i % 2 else 0.3 * float(min(ses))
        out[f"r{i}"] = [(round_dyadic(mu + rng.gauss(0, tau)), s) for s in ses]
    return out


def check_readback(plink: str) -> str:
    rng = random.Random(1026)
    variants = random_variants(rng, 40)
    base = pm.run_meta(plink, qt_rows(variants), QT)
    runs = {s: pm.run_meta(plink, qt_rows(variants, s), QT) for s in (SCALE, SCALE + 4)}
    max_re_ulps = 0
    re_ulps = []
    for snp, inputs in variants.items():
        rec = {}
        for s, run in runs.items():
            row = run.rows[snp]
            for col in ("P", "P(R)", "Q", "I", "N"):
                expect(row[col] == base.rows[snp][col], f"{snp} {col} changed at 2^{s}")
            rec[s] = (pm.readback(row["BETA"], s), pm.readback(row["BETA(R)"], s))
        expect(
            rec[SCALE] == rec[SCALE + 4],
            f"{snp}: readback differs between scales {rec}",
        )
        fe, re = rec[SCALE]
        emulated = pm.plink_fe_emulation(
            [float(b) for b, _ in inputs], [float(s) for _, s in inputs]
        )
        expect(fe == emulated, f"{snp}: FE {fe!r} != sum(b*w)*(1/sum w) {emulated!r}")
        for col, value in (("BETA", fe), ("BETA(R)", re)):
            printed = base.rows[snp][col]
            expect(
                pm.consistent_fixed4(printed, value),
                f"{snp} {col}: {printed} vs {value!r}",
            )
        exact_re = float(exact_dl(inputs))
        re_ulps.append(ulps(re, exact_re))
        max_re_ulps = max(max_re_ulps, re_ulps[-1])
    re_ulps.sort()
    return (
        f"{len(variants)} variants: 2^{SCALE} and 2^{SCALE + 4} readbacks identical, P/P(R)/Q/I/N unchanged, "
        f"FE = sum(b*w)*(1/sum w) (k = 1: the input beta) bit-exact on all; BETA(R) vs exact DL median {re_ulps[len(re_ulps) // 2]} ulp, "
        f"max {max_re_ulps} ulp"
    )


def check_tie_window(plink: str) -> str:
    bases = [
        "0.00125",
        "0.12345",
        "1.23445",
        "9.87645",
        "12.34565",
        "99.87645",
        "123.45665",
        "1234.56785",
        "12345.67885",
        "99999.12345",
    ]
    cases = []
    # Odd 4th decimals round half-even away from zero, so the separating offset
    # points the other way.
    bases += ["0.12355", "7.65435", "345.67895"]
    for b in [*bases, *("-" + b for b in bases[1:4])]:
        decade = 10 ** max(0, math.floor(math.log10(abs(float(b)))))
        separating = [
            sign
            for sign in (1, -1)
            if pm.half_even_4(Decimal(b))
            != format(float(Decimal(b) + sign * Decimal("4e-14") * decade), ".4f")
        ]
        expect(len(separating) == 1, f"{b}: no single separating direction")
        sign = separating[0]
        cases.append((b, Decimal(b) + sign * Decimal("4e-14") * decade, "tie"))
        cases.append(
            (b, Decimal(b) + sign * Decimal(str(pm.tie_window(float(b)))), "correct")
        )
    # Inside the window the decade rule would give at this magnitude.
    for b in ("123456.78925", "524287.12345", "16777215.12345"):
        cases.append((b, Decimal(b) + Decimal("1e-9"), "correct"))
    qt = [
        pm.AssocRow(f"t{i}", 1, 10 + i, format(v, "f"), "1").line(float(v), 1.0)
        for i, (_, v, _) in enumerate(cases)
    ]
    dummy = [pm.AssocRow("zz", 22, 1, "1", "1").line(1.0, 1.0)]
    run = pm.run_meta(
        plink, [pm.assoc_text(pm.QT_HEADER, qt), pm.assoc_text(pm.QT_HEADER, dummy)], QT
    )
    odds = [
        pm.AssocRow(f"o{i}", 1, 10 + i, format(v, "f"), "1").line(
            math.log(float(v)), 1.0
        )
        for i, (_, v, _) in enumerate(cases)
        if 0 < float(v) < 1e4
    ]
    binary = pm.run_meta(
        plink,
        [pm.assoc_text(pm.BINARY_HEADER, odds), pm.assoc_text(pm.BINARY_HEADER, dummy)],
        ["report-all"],
        suffix=".assoc.logistic",
    )
    checked = 0
    for i, (b, v, kind) in enumerate(cases):
        x = float(v)
        tie = pm.half_even_4(Decimal(b))
        correct = format(x, ".4f")
        expect(tie != correct, f"{v}: case does not separate the two rules")
        want = tie if kind == "tie" else correct
        for col, rows, key in (
            ("BETA", run.rows, f"t{i}"),
            ("OR", binary.rows, f"o{i}"),
        ):
            if key not in rows:
                continue
            got = rows[key][col]
            expect(got == want, f"{col} {v}: printed {got}, expected {kind} ({want})")
            checked += 1
    return (
        f"{checked} fields: within 4e-14*10^(d-1) of a midpoint rounds half-even, "
        "at 1e-13*10^(d-1) correctly rounded, correctly rounded from 1e5 (BETA and OR)"
    )


def boundary_safe(p: float, margin: float = 1e-9) -> bool:
    """``%.4g`` of every value within ``margin`` relative of ``p`` is the same."""
    return pm.format_p(p * (1 - margin)) == pm.format_p(p * (1 + margin))


def check_p_formula(plink: str) -> str:
    rng = random.Random(907)
    sweep = {
        f"z{i}": [(round_dyadic(z), Fraction(1))]
        for i, z in enumerate(
            [0.0, *(rng.uniform(lo, lo + 1) for lo in range(37) for _ in range(6))]
        )
    }
    heterogeneous = {
        snp: inputs
        for snp, inputs in random_variants(random.Random(908), 160).items()
        if _tau2(inputs) > 0
    }
    run = pm.run_meta(plink, qt_rows({**sweep, **heterogeneous}), QT)
    checked = skipped = 0
    for snp, inputs in {**sweep, **heterogeneous}.items():
        for col, tau2 in (("P", Fraction(0)), ("P(R)", _tau2(inputs))):
            beta, total = exact_pool(inputs, tau2)
            z = abs(float(beta)) * math.sqrt(float(total))
            p = math.erfc(z / math.sqrt(2))
            if not boundary_safe(p):
                skipped += 1
                continue
            got = run.rows[snp][col]
            expect(
                got == pm.format_p(p),
                f"{snp} {col}: printed {got}, %.4g(erfc(|z|/sqrt 2)) = {pm.format_p(p)} (z {z!r})",
            )
            checked += 1
    return (
        f"{checked} fields equal %.4g(erfc(|z|/sqrt 2)): {len(sweep)} single-cohort z in [0, 37), "
        f"{len(heterogeneous)} heterogeneous variants (P and P(R)); "
        f"{skipped} within 1e-9 of a 4-digit boundary skipped"
    )


def check_p_underflow(plink: str) -> str:
    zs = ["37.5", "37.6", "37.62", "37.64", "37.65", "37.66", "38", "40"]
    rows = [
        pm.AssocRow(f"u{i}", 1, 10 + i, z, "1").line(float(z), 1.0)
        for i, z in enumerate(zs)
    ]
    dummy = [pm.AssocRow("zz", 22, 1, "1", "1").line(1.0, 1.0)]
    run = pm.run_meta(
        plink,
        [pm.assoc_text(pm.QT_HEADER, rows), pm.assoc_text(pm.QT_HEADER, dummy)],
        QT,
    )
    for i, z in enumerate(zs):
        row = run.rows[f"u{i}"]
        if float(z) >= 37.65:
            expect(row["P"] == "0" and row["P(R)"] == "0", f"z={z}: P {row['P']}")
        else:
            want = pm.format_p(math.erfc(float(z) / math.sqrt(2)))
            expect(
                row["P"] == want and row["P(R)"] == want,
                f"z={z}: P {row['P']} vs {want}",
            )
            expect(float(row["P"]) < 1e-307 or float(z) < 37.5, f"z={z}")
    return "P printed to 4 digits into the subnormal range (z <= 37.64), exactly 0 from z = 37.65"


def beta_bound(k: int, s_mag: float) -> float:
    """Forward error of a k-cohort pooled beta; mirrors ``beta_bound`` in Rust."""
    return (2 * k + 8) * U * s_mag


def magnitude(inputs) -> float:
    w = [1 / (s * s) for _, s in inputs]
    return float(
        sum((wi * abs(b) for wi, (b, _) in zip(w, inputs)), Fraction(0))
        / sum(w, Fraction(0))
    )


def recovery_bound(inputs, probe, beta, beta_p) -> float:
    """Relative error of the recovered weight sum; see ``probe_se_rel_bound`` in Rust."""
    k = len(inputs)
    e = beta_bound(k, magnitude(inputs))
    e_p = beta_bound(k + 1, magnitude([*inputs, probe]))
    r1 = e_p / abs(float(probe[0]) - beta_p)
    r2 = (e + e_p) / abs(beta_p - beta)
    return (r1 + r2) / (1 - r2)


def check_probe_se(plink: str) -> str:
    rng = random.Random(4)
    variants = random_variants(rng, 30)
    with_probe = {
        snp: [*inputs, pm.probe_for(inputs)] for snp, inputs in variants.items()
    }
    base = pm.run_meta(plink, qt_rows(variants, SCALE), QT)
    probed = pm.run_meta(plink, qt_rows(with_probe, SCALE), QT)
    worst, worst_ratio = 0.0, 0.0
    for snp, inputs in variants.items():
        probe = with_probe[snp][-1]
        beta = pm.readback(base.rows[snp]["BETA"], SCALE)
        beta_p = pm.readback(probed.rows[snp]["BETA"], SCALE)
        recovered = pm.recovered_sum_w(probe, beta, beta_p)
        exact = sum((1 / (s * s) for _, s in inputs), Fraction(0))
        rel = abs(float((recovered - exact) / exact))
        bound = recovery_bound(inputs, probe, beta, beta_p)
        expect(
            rel <= bound,
            f"{snp}: recovered sum(w) rel error {rel:.3e} > bound {bound:.3e}",
        )
        worst = max(worst, rel)
        worst_ratio = max(worst_ratio, rel / bound)
    return (
        f"{len(variants)} variants: probe-recovered sum(w) within {worst:.2e} relative of exact "
        f"(max error/bound {worst_ratio:.3f})"
    )


def check_binary_ln_or(plink: str) -> str:
    rng = random.Random(6)
    variants: dict[str, list[tuple[Fraction, Fraction, str]]] = {}
    while len(variants) < 30:
        k = rng.randint(2, 4)
        inputs = []
        while len(inputs) < k:
            b = round_dyadic(rng.gauss(0.0, 0.4), bits=12)
            text = pm.log_exact_or(float(b))
            if text is not None:
                inputs.append((b, round_dyadic(log_uniform(rng, 0.05, 0.4)), text))
        variants[f"b{len(variants)}"] = inputs
    width = 4
    or_files, log_files, qt_files = ([[] for _ in range(width)] for _ in range(3))
    for j, (snp, inputs) in enumerate(variants.items()):
        for c, (b, s, text) in enumerate(inputs):
            se = pm.exact_decimal(s)
            or_files[c].append(
                pm.AssocRow(snp, 1, 100 + j, text, se).line(float(b), float(s))
            )
            row = pm.AssocRow(snp, 1, 100 + j, pm.exact_decimal(b), se).line(
                float(b), float(s)
            )
            log_files[c].append(row)
            qt_files[c].append(row)
    by_or = pm.run_meta(
        plink,
        [pm.assoc_text(pm.BINARY_HEADER, r) for r in or_files],
        ["report-all"],
        suffix=".assoc.logistic",
    )
    by_log = pm.run_meta(
        plink,
        [pm.assoc_text(pm.QT_HEADER, r) for r in log_files],
        ["logscale", "report-all"],
    )
    by_qt = pm.run_meta(plink, [pm.assoc_text(pm.QT_HEADER, r) for r in qt_files], QT)
    scaled = qt_rows(
        {snp: [(b, s) for b, s, _ in v] for snp, v in variants.items()}, SCALE
    )
    by_scaled = pm.run_meta(plink, scaled, QT)
    expect(by_or.text == by_log.text, "OR input and logscale BETA input differ")
    expect(by_or.text.splitlines()[0] == pm.META_HEADER_BINARY, "binary header")
    for snp in variants:
        a, q = by_or.rows[snp], by_qt.rows[snp]
        for col in ("N", "P", "P(R)", "Q", "I"):
            expect(a[col] == q[col], f"{snp} {col}: binary {a[col]} vs qt {q[col]}")
        for col, beta_col in (("OR", "BETA"), ("OR(R)", "BETA(R)")):
            beta = pm.readback(by_scaled.rows[snp][beta_col], SCALE)
            expect(
                pm.consistent_fixed4(a[col], math.exp(beta)),
                f"{snp} {col} {a[col]} vs exp({beta!r})",
            )
    return (
        f"{len(variants)} variants: OR input (log(OR) exact) == logscale BETA input byte for byte; "
        "N/P/P(R)/Q/I equal the + qt run on the same log-ORs; OR = exp(qt pooled double)"
    )


CHECKS: list[tuple[str, Callable[[str], str]]] = [
    ("output_format", check_output_format),
    ("double_parse", check_double_parse),
    ("readback", check_readback),
    ("tie_window", check_tie_window),
    ("p_formula", check_p_formula),
    ("p_underflow", check_p_underflow),
    ("probe_se", check_probe_se),
    ("binary_ln_or", check_binary_ln_or),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--plink", help="PLINK 1.9 binary (default: PLINK_BIN, then PATH)"
    )
    parser.add_argument(
        "--allow-skip",
        action="store_true",
        help="exit 0 when PLINK is missing; a skip is not a pass",
    )
    args = parser.parse_args()
    plink = pm.resolve_plink(args.plink)
    if plink is None:
        print(
            "SKIP: no PLINK 1.9 binary (--plink, PLINK_BIN, plink1.9, plink)",
            file=sys.stderr,
        )
        return 0 if args.allow_skip else 2
    print(f"{pm.plink_version(plink)} ({plink})")
    failed = 0
    for name, check in CHECKS:
        try:
            detail = check(plink)
            print(f"PASS {name}: {detail}")
        except CheckFailed as e:
            failed += 1
            print(f"FAIL {name}: {e}")
    print(f"{len(CHECKS) - failed} of {len(CHECKS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

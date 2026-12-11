#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Regenerate the PLINK 1.9 ``--meta-analysis`` fixtures for the meta oracle.

Writes, under ``crates/empiroar-gwas/tests/meta_reference/``:

- ``cohort{1..6}.assoc`` and ``plink.meta``: quantitative inputs and PLINK's
  unscaled ``+ qt report-all`` output (Tier 2);
- ``plink_readback.json``: PLINK doubles recovered from extra runs (Tier 3):
  the fixed-effect and random-effects BETA read back from inputs scaled by
  ``2**60``, the pooled beta with a probe cohort added (which recovers
  ``sum(w)``, hence PLINK's fixed-effect SE), and the exact reference values
  the bounds and attributions need;
- ``binary/cohort{1..6}.assoc.logistic`` and ``binary/plink.meta``: OR inputs
  and PLINK's ``report-all`` output without ``+ qt`` (Tier 2 only);
- ``manifest.json`` and ``binary/manifest.json``.

Every per-cohort beta (log-OR for binary) and SE is a dyadic rational exact in
``f32``, written as its exact decimal, so PLINK (which parses correctly rounded
doubles) and empiroar (which stores ``f32``) pool identical numbers. A binary
OR is the exact decimal of a double ``D`` with ``log(D) == beta`` in the libm
PLINK links; the generator checks that PLINK's output on those ORs is
byte-identical to ``logscale`` on the betas themselves.

Every printed BETA and BETA(R) must be consistent with PLINK's read-back
double under the oracle's tie rule (``plink_meta.consistent_fixed4``, the
Python twin of Rust's ``fixed4_accepts``). The two ``near_tie`` variants pool
to ``4e-14`` from a 5th-decimal midpoint, so ``plink.meta`` holds PLINK's
half-even prints ``0.0312`` and ``-0.0000`` where correct rounding gives
``0.0313`` and ``-0.0001``; the Rust tests check the same pairs.

Binary has no Tier 3. Recovering doubles relies on scaling every input by
``2**60``, which scales the pooled beta exactly; an odds ratio would have to
become ``OR**(2**60)``, and ``exp`` of a scaled log-OR overflows. Shifting
log-ORs instead is not exact in floating point. Binary pooling is the ``+ qt``
arithmetic on ``ln(OR)``, which the quantitative Tier 3 pins.

The case builders and the exact evaluation come from
``refresh_mp_reference.py``.

Usage::

    uv run tests/meta_reference_oracle/refresh_plink_reference.py [--plink PATH]
    uv run tests/meta_reference_oracle/refresh_plink_reference.py --check
"""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import sys
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import plink_meta as pm
import refresh_mp_reference as mpr
from mpmath import mpf

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "crates/empiroar-gwas/tests/meta_reference"
GENERATOR = "tests/meta_reference_oracle/refresh_plink_reference.py"
SEED = 20261026
N_COHORTS = 6
SCALE = 60
CHECK_SCALE = 64
# PLINK readback needs |x| * 2**60 >= 2**39; keep a factor-2 margin.
MIN_READBACK = Fraction(1, 1 << 20)
# Reference p-values near P_FLOOR (1e-308) are rejected: both sides are within
# a rounding of the floor there.
P_FLOOR_BAND = (mpf("5e-309"), mpf("3e-308"))
MAX_ATTEMPTS = 400
MAX_NUDGE = 1 << 14

getcontext().prec = 60

Inputs = list[tuple[Fraction, Fraction]]
Accept = Callable[[mpr.Evaluation], bool]


@dataclass(frozen=True)
class Spec:
    case_class: str
    k: int
    build: Callable[[random.Random], Inputs]
    accept: Accept


def always(_: mpr.Evaluation) -> bool:
    return True


def homogeneous(ev: mpr.Evaluation) -> bool:
    return ev.q_stat is not None and ev.q_stat <= Fraction(9, 10) * ev.df


def heterogeneous(ev: mpr.Evaluation) -> bool:
    return ev.q_stat is not None and ev.q_stat >= 2 * ev.df and ev.tau2 > 0


def identical(ev: mpr.Evaluation) -> bool:
    return ev.q_stat == 0


def zero(ev: mpr.Evaluation) -> bool:
    return ev.fe.beta == 0 and ev.re.beta == 0


def p_between(low: str, high: str) -> Accept:
    return lambda ev: mpf(low) <= ev.fe.p <= mpf(high)


def moderate_heterogeneity(ev: mpr.Evaluation) -> bool:
    return ev.q_stat is not None and ev.q_stat > ev.df and ev.tau2 > 0


def fixed(inputs: Inputs) -> Callable[[random.Random], Inputs]:
    return lambda _rng: list(inputs)


def f32_nearest(x: Fraction) -> Fraction:
    return Fraction(struct.unpack("<f", struct.pack("<f", float(x)))[0])


def near_midpoint(midpoint: Fraction, offset: Fraction) -> Inputs:
    """Two cohorts pooling to about ``midpoint + offset``: the ``f32`` nearest the
    midpoint at weight ``2**20`` and a correcting beta at weight ``2**-20``, so
    an ``offset`` of ``4e-14`` lands where PLINK prints the midpoint rounded
    half-even instead of correctly rounded."""
    s1, s2 = Fraction(1, 1 << 10), Fraction(1 << 10)
    b1 = f32_nearest(midpoint)
    total = 1 / (s1 * s1) + 1 / (s2 * s2)
    b2 = f32_nearest(((midpoint + offset) * total - b1 / (s1 * s1)) * s2 * s2)
    return [(b1, s1), (b2, s2)]


def noisy_case(scale: mpr.Scale, k: int, spread: tuple[float, float]):
    """A shared effect plus noise of ``spread`` times each cohort's SE, so Q and
    the pooled p mostly land in PLINK's printable range."""

    def build(rng: random.Random) -> Inputs:
        se_values = mpr.ses(rng, scale, k)
        mu = rng.gauss(0.0, scale.beta_sd / 4)
        f = rng.uniform(*spread)
        return mpr.quantize([mu + rng.gauss(0.0, f * s) for s in se_values], se_values)

    return build


def specs(scale: mpr.Scale, binary: bool) -> list[Spec]:
    reps = 1 if binary else 2
    out = [
        Spec("single_study", 1, mpr.random_case(scale, 1), always)
        for _ in range(9 * reps)
    ]
    for k in range(2, N_COHORTS + 1):
        out += [
            Spec("random", k, mpr.random_case(scale, k), always)
            for _ in range(2 * reps)
        ]
        out += [
            Spec("noisy", k, noisy_case(scale, k, (0.5, 2.0)), always)
            for _ in range(6 * reps)
        ]
        out += [
            Spec("homogeneous", k, mpr.homogeneous_case(scale, k), homogeneous)
            for _ in range(3 * reps)
        ]
        out += [
            Spec(
                "heterogeneous",
                k,
                noisy_case(scale, k, (1.5, 3.0)),
                moderate_heterogeneity,
            )
            for _ in range(3 * reps)
        ]
        out += [
            Spec("heterogeneous", k, mpr.heterogeneous_case(scale, k), heterogeneous)
            for _ in range(2 * reps)
        ]
    for k, spread in ((3, 1e2), (4, 1e3), (6, 1e4)):
        out += [
            Spec(
                "se_spread",
                k,
                mpr.se_spread_case(scale, k, spread, False),
                heterogeneous,
            )
            for _ in range(reps + 1)
        ]
    out += [
        Spec(
            "extreme_z",
            2,
            mpr.target_z_case(scale, 2, "1e-100"),
            p_between("1e-101", "1e-99"),
        ),
        Spec(
            "p_subnormal",
            1,
            mpr.target_z_case(scale, 1, "2e-309"),
            p_between("5e-310", "4e-309"),
        ),
        Spec(
            "p_subnormal",
            3,
            mpr.target_z_case(scale, 3, "2e-309"),
            p_between("5e-310", "4e-309"),
        ),
        Spec(
            "p_zero", 1, mpr.target_z_case(scale, 1, "1e-320"), p_between("0", "3e-310")
        ),
        Spec(
            "p_zero", 2, mpr.target_z_case(scale, 2, "1e-320"), p_between("0", "3e-310")
        ),
        Spec(
            "p_zero", 4, mpr.target_z_case(scale, 4, "1e-400"), p_between("0", "3e-310")
        ),
        Spec("zero_beta", 3, mpr.zero_beta_case(scale, 3, symmetric=False), zero),
        Spec("zero_beta", 2, mpr.zero_beta_case(scale, 2, symmetric=True), zero),
        Spec("identical_betas", 2, mpr.identical_betas_case(scale, 2), identical),
        Spec("identical_betas", 5, mpr.identical_betas_case(scale, 5), identical),
    ]
    f = Fraction
    if binary:
        out += [Spec("wide", 1, fixed([(f(12), f(4))]), always)]
    else:
        out += [
            Spec("exact_tie", 1, fixed([(f(1, 32), f(1, 16))]), always),
            Spec(
                "exact_tie",
                2,
                fixed([(f(3, 32), f(1, 4)), (f(3, 32), f(1, 8))]),
                always,
            ),
            Spec("tiny_negative", 1, fixed([(-f(1, 1 << 20), f(1, 16))]), always),
            Spec("near_tie", 2, fixed(near_midpoint(f(1, 32), f(4, 10**14))), always),
            Spec(
                "near_tie",
                2,
                fixed(near_midpoint(-f(5, 10**5), -f(4, 10**14))),
                always,
            ),
            Spec("wide", 1, fixed([(f(1048579, 8), f(4096))]), always),
            Spec(
                "wide",
                2,
                fixed([(f(1048579, 8), f(4096)), (f(262143, 2), f(8192))]),
                always,
            ),
        ]
    return out


def log_exact(beta: Fraction, symmetric: bool) -> Fraction | None:
    """Nearest 20-bit-mantissa neighbour of ``beta`` whose OR text exists."""
    if beta == 0:
        return beta
    m, e = math.frexp(float(beta))
    n0 = round(m * (1 << mpr.MANTISSA_BITS))
    for step in range(MAX_NUDGE):
        for n in (n0 + step, n0 - step) if step else (n0,):
            cand = Fraction(n) * Fraction(2) ** (e - mpr.MANTISSA_BITS)
            if pm.log_exact_or(float(cand)) and (
                not symmetric or pm.log_exact_or(-float(cand))
            ):
                return cand
    return None


def readback_safe(ev: mpr.Evaluation) -> bool:
    return all(b == 0 or abs(b) >= MIN_READBACK for b in (ev.fe.beta, ev.re.beta))


def near_floor(ev: mpr.Evaluation) -> bool:
    low, high = P_FLOOR_BAND
    return any(low <= p <= high for p in ev.p_values())


def draw(rng: random.Random, spec: Spec, binary: bool) -> tuple[Inputs, mpr.Evaluation]:
    for _ in range(MAX_ATTEMPTS):
        inputs = spec.build(rng)
        if binary:
            symmetric = spec.case_class == "zero_beta" and len(inputs) == 2
            nudged = [(log_exact(b, symmetric), s) for b, s in inputs]
            if any(b is None for b, _ in nudged):
                continue
            if symmetric:
                nudged[1] = (-nudged[0][0], nudged[1][1])
            if spec.case_class == "identical_betas":
                nudged = [(nudged[0][0], s) for _, s in nudged]
            inputs = nudged
        if any(s <= 0 for _, s in inputs):
            continue
        ev = mpr.evaluate(inputs)
        if spec.accept(ev) and readback_safe(ev) and not near_floor(ev):
            return inputs, ev
    raise RuntimeError(f"{spec.case_class} k={spec.k}: no accepted draw")


@dataclass
class Variant:
    snp: str
    case_class: str
    chrom: int
    bp: int
    alleles: tuple[str, str]
    cohorts: list[int]
    inputs: Inputs
    ev: mpr.Evaluation


ALLELES = [("A", "G"), ("C", "T"), ("G", "A"), ("T", "C")]


def build_variants(rng: random.Random, prefix: str, binary: bool) -> list[Variant]:
    scale = mpr.BINARY if binary else mpr.QT
    out = []
    for i, spec in enumerate(specs(scale, binary)):
        inputs, ev = draw(rng, spec, binary)
        out.append(
            Variant(
                snp=f"{prefix}{i + 1:03d}",
                case_class=spec.case_class,
                chrom=1 + i // 64,
                bp=10_000 * (i % 64 + 1) + i,
                alleles=ALLELES[i % len(ALLELES)],
                cohorts=sorted(rng.sample(range(N_COHORTS), len(inputs))),
                inputs=inputs,
                ev=ev,
            )
        )
    return out


def cohort_texts(
    variants: list[Variant],
    header: str,
    effect: Callable[[Fraction], str],
    scale: int = 0,
    probe: bool = False,
) -> list[str]:
    rows: list[list[str]] = [[] for _ in range(N_COHORTS + probe)]
    for v in variants:
        placed = list(zip(v.cohorts, v.inputs))
        if probe:
            placed.append((N_COHORTS, pm.probe_for(v.inputs)))
        for c, (b, s) in placed:
            row = pm.AssocRow(
                v.snp,
                v.chrom,
                v.bp,
                effect(b * Fraction(2) ** scale),
                pm.scaled_decimal(s, scale),
                a1=v.alleles[0],
                a2=v.alleles[1],
                nmiss=1000 + 100 * c,
            )
            rows[c].append(row.line(float(b), float(s)))
    return [pm.assoc_text(header, r) for r in rows]


def command_text(plink: str, files: list[str], modifiers: list[str]) -> str:
    return " ".join(pm.meta_command(Path(plink).name, files, modifiers))


def readback_record(
    v: Variant,
    plain: dict[str, str],
    scaled: dict[str, str],
    rechecked: dict[str, str],
    probed: dict[str, str],
) -> dict:
    fe = pm.readback(scaled["BETA"], SCALE)
    re = pm.readback(scaled["BETA(R)"], SCALE)
    if (fe, re) != (
        pm.readback(rechecked["BETA"], CHECK_SCALE),
        pm.readback(rechecked["BETA(R)"], CHECK_SCALE),
    ):
        raise RuntimeError(
            f"{v.snp}: readback differs between 2^{SCALE} and 2^{CHECK_SCALE}"
        )
    for col in ("N", "P", "P(R)", "Q", "I"):
        if plain[col] != scaled[col]:
            raise RuntimeError(f"{v.snp}: {col} changed under 2^{SCALE} scaling")
    emulated = pm.plink_fe_emulation(
        [float(b) for b, _ in v.inputs], [float(s) for _, s in v.inputs]
    )
    if fe != emulated:
        raise RuntimeError(
            f"{v.snp}: PLINK FE {fe!r} is not sum(b*w)*(1/sum w) {emulated!r}"
        )
    for col, value in (("BETA", fe), ("BETA(R)", re)):
        if not pm.consistent_fixed4(plain[col], value):
            raise RuntimeError(
                f"{v.snp} {col}: PLINK printed {plain[col]} for its double {value!r}"
            )
    if v.case_class == "near_tie" and not pm.fixed4_tie(plain["BETA"], fe):
        raise RuntimeError(
            f"{v.snp}: PLINK printed {plain['BETA']} for {fe!r}, not the half-even midpoint"
        )
    probe = pm.probe_for(v.inputs)
    probe_beta = pm.readback(probed["BETA"], SCALE)
    sum_w = pm.recovered_sum_w(probe, fe, probe_beta)
    se = (Decimal(sum_w.denominator) / Decimal(sum_w.numerator)).sqrt()
    ev = v.ev
    return {
        "snp": v.snp,
        "class": v.case_class,
        "plink": {
            "fe_beta": repr(fe),
            "re_beta": repr(re),
            "fe_beta_2p60": scaled["BETA"],
            "re_beta_2p60": scaled["BETA(R)"],
            "probe_beta_in": pm.exact_decimal(probe[0]),
            "probe_se_in": pm.exact_decimal(probe[1]),
            "probe_pooled": repr(probe_beta),
            "probe_pooled_2p60": probed["BETA"],
            "fe_se": format(se, ".25e"),
        },
        "exact": {
            "fe_beta": mpr.fmt(ev.fe.beta),
            "fe_se": mpr.fmt(ev.fe.se),
            "sum_w": mpr.fmt(ev.fe.sum_w),
            "re_beta": mpr.fmt(ev.re.beta),
            "tau2": mpr.fmt(ev.tau2),
            "dl_c": None if ev.dl_c is None else mpr.fmt(ev.dl_c),
            "q_stat": None if ev.q_stat is None else mpr.fmt(ev.q_stat),
        },
    }


def render_json(header: dict, records: list[dict]) -> str:
    head = json.dumps(header, indent=1)[:-2]
    body = ",\n".join("  " + json.dumps(r, separators=(",", ":")) for r in records)
    return f'{head},\n "variants": [\n{body}\n ]\n}}\n'


def generate(plink: str) -> dict[Path, str]:
    version = pm.plink_version(plink)
    rng = random.Random(SEED)
    qt = build_variants(rng, "q", binary=False)
    binary = build_variants(rng, "b", binary=True)
    files: dict[Path, str] = {}

    qt_files = [f"cohort{i}.assoc" for i in range(1, N_COHORTS + 1)]
    probe_files = [*qt_files, f"cohort{N_COHORTS + 1}.assoc"]
    modifiers = ["qt", "report-all"]
    plain_texts = cohort_texts(qt, pm.QT_HEADER, pm.exact_decimal)
    plain = pm.run_meta(plink, plain_texts, modifiers)
    scaled = pm.run_meta(
        plink, cohort_texts(qt, pm.QT_HEADER, pm.exact_decimal, SCALE), modifiers
    )
    rechecked = pm.run_meta(
        plink, cohort_texts(qt, pm.QT_HEADER, pm.exact_decimal, CHECK_SCALE), modifiers
    )
    probed = pm.run_meta(
        plink,
        cohort_texts(qt, pm.QT_HEADER, pm.exact_decimal, SCALE, probe=True),
        modifiers,
    )
    if set(plain.rows) != {v.snp for v in qt}:
        raise RuntimeError("plink.meta does not hold every quantitative variant")
    for name, text in zip(qt_files, plain_texts):
        files[FIXTURES / name] = text
    files[FIXTURES / "plink.meta"] = plain.text
    records = [
        readback_record(
            v,
            plain.rows[v.snp],
            scaled.rows[v.snp],
            rechecked.rows[v.snp],
            probed.rows[v.snp],
        )
        for v in qt
    ]
    near_ties = sorted(
        plain.rows[v.snp]["BETA"] for v in qt if v.case_class == "near_tie"
    )
    if near_ties != ["-0.0000", "0.0312"]:
        raise RuntimeError(f"near_tie variants printed {near_ties}")
    files[FIXTURES / "plink_readback.json"] = render_json(
        {
            "generator": GENERATOR,
            "plink_version": version,
            "seed": SEED,
            "scale_exp": SCALE,
            "doubles": "fe_beta, re_beta and probe_pooled are PLINK's doubles as shortest round-trip "
            "decimals; *_2p60 is the BETA PLINK printed for inputs scaled by 2^60",
            "fe_se": "sqrt(1/sum_w), sum_w = w_p (b_p - probe_pooled)/(probe_pooled - fe_beta) "
            "evaluated exactly, w_p = 1/probe_se_in^2",
            "exact": "rational evaluation (refresh_mp_reference.py), 30 significant digits",
        },
        records,
    )
    files[FIXTURES / "manifest.json"] = (
        json.dumps(
            {
                "generator": GENERATOR,
                "plink_version": version,
                "seed": SEED,
                "qt": True,
                "effect_column": "BETA",
                "n_cohorts": N_COHORTS,
                "n_variants": len(qt),
                "classes": sorted({v.case_class for v in qt}),
                "commands": {
                    "plink.meta": command_text(plink, qt_files, modifiers),
                    f"readback (inputs x 2^{SCALE})": command_text(
                        plink, qt_files, modifiers
                    ),
                    f"readback check (inputs x 2^{CHECK_SCALE})": command_text(
                        plink, qt_files, modifiers
                    ),
                    f"probe (inputs x 2^{SCALE}, probe cohort {N_COHORTS + 1})": command_text(
                        plink, probe_files, modifiers
                    ),
                },
            },
            indent=1,
        )
        + "\n"
    )

    bin_files = [f"cohort{i}.assoc.logistic" for i in range(1, N_COHORTS + 1)]
    or_texts = cohort_texts(
        binary, pm.BINARY_HEADER, lambda b: pm.log_exact_or(float(b)) or "NA"
    )
    by_or = pm.run_meta(plink, or_texts, ["report-all"], suffix=".assoc.logistic")
    by_log = pm.run_meta(
        plink,
        cohort_texts(binary, pm.QT_HEADER, pm.exact_decimal),
        ["logscale", "report-all"],
    )
    if by_or.text != by_log.text:
        raise RuntimeError("binary OR input and logscale BETA input disagree")
    if set(by_or.rows) != {v.snp for v in binary}:
        raise RuntimeError("binary plink.meta does not hold every variant")
    for name, text in zip(bin_files, or_texts):
        files[FIXTURES / "binary" / name] = text
    files[FIXTURES / "binary" / "plink.meta"] = by_or.text
    files[FIXTURES / "binary" / "manifest.json"] = (
        json.dumps(
            {
                "generator": GENERATOR,
                "plink_version": version,
                "seed": SEED,
                "qt": False,
                "effect_column": "OR",
                "n_cohorts": N_COHORTS,
                "n_variants": len(binary),
                "classes": sorted({v.case_class for v in binary}),
                "command": command_text(plink, bin_files, ["report-all"]),
                "logscale_check": command_text(
                    plink,
                    [f"cohort{i}.assoc" for i in range(1, N_COHORTS + 1)],
                    ["logscale", "report-all"],
                )
                + " (BETA = ln(OR) exactly; output byte-identical)",
                "tier3": "none: the 2^60 readback scales inputs, which an OR cannot express "
                "(OR^(2^60) overflows) and a log-OR shift does not do exactly",
            },
            indent=1,
        )
        + "\n"
    )
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--plink", help="PLINK 1.9 binary (default: PLINK_BIN, then PATH)"
    )
    parser.add_argument(
        "--check", action="store_true", help="exit non-zero if a fixture is stale"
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
    files = generate(plink)
    stale = [p for p, text in files.items() if not p.exists() or p.read_text() != text]
    if args.check:
        for p in stale:
            print(f"stale: {p.relative_to(ROOT)}", file=sys.stderr)
        print(f"{len(files) - len(stale)} of {len(files)} fixture files up to date")
        return 1 if stale else 0
    for p, text in files.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    total = sum(len(t) for t in files.values())
    print(f"wrote {len(files)} files ({total} bytes), {len(stale)} changed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

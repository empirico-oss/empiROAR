#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Regenerate the 50-digit reference for the IVW meta aggregators.

Writes ``crates/empiroar-gwas/tests/meta_reference/mp/expected.json``, read by
``crates/empiroar-gwas/src/meta/mp_reference_tests.rs``.

Every per-cohort beta and SE is a dyadic rational ``n * 2**e`` with
``|n| <= 2**20``, so it is exact in ``f32``, in ``double``, and as a finite
decimal string. The sums, the pooled betas, Cochran's Q, the DerSimonian-Laird
``c`` and ``tau2`` are evaluated as exact rationals (``fractions.Fraction``).
Only ``sqrt``, ``erfc`` and the regularized upper incomplete gamma function go
through mpmath, at ``mp.dps = 50``.

Formulas, from the published papers only:

- Fixed effect (inverse-variance weighted): ``w_i = 1/se_i^2``,
  ``beta = sum(w beta)/sum(w)``, ``se = sqrt(1/sum(w))``, ``z = beta/se``,
  ``p = erfc(|z|/sqrt(2))``.
- Cochran (1954): ``Q = sum w_i (beta_i - beta_FE)^2`` on ``k - 1`` degrees of
  freedom; ``q_p = Q(df/2, Q/2)``, the regularized upper incomplete gamma.
- Higgins and Thompson (2002): ``I2 = max(0, (Q - df)/Q) * 100``, ``0`` when
  ``Q = 0``.
- DerSimonian and Laird (1986): ``c = sum(w) - sum(w^2)/sum(w)``,
  ``tau2 = max(0, (Q - df)/c)``, ``w*_i = 1/(se_i^2 + tau2)``, random-effects
  beta, SE, z and p as above with ``w*``. Heterogeneity uses the fixed-effect
  beta.

``k = 1`` has no heterogeneity (``het`` fields are ``null``) and
``tau2 = 0``, so the random-effects row equals the fixed-effect row.

Usage::

    uv run tests/meta_reference_oracle/refresh_mp_reference.py          # rewrite
    uv run tests/meta_reference_oracle/refresh_mp_reference.py --check  # diff only
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import mpmath
from mpmath import mp, mpf

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "crates/empiroar-gwas/tests/meta_reference/mp/expected.json"
GENERATOR = "tests/meta_reference_oracle/refresh_mp_reference.py"

SEED = 20261016
DPS = 50
SIGNIFICANT_DIGITS = 30
MANTISSA_BITS = 20
# Mirrors `MAX_COHORTS` in crates/empiroar-gwas/src/meta/sink_builder.rs.
MAX_COHORTS = 64
# Reference p-values in this band are rejected: below 1e-300 the Rust gate
# switches from a relative check to "the output is exactly P_FLOOR (1e-308)",
# and the values in between are subnormal or within reach of the floor.
FORBIDDEN_P_BAND = (mpf("1e-310"), mpf("1e-300"))
MAX_ATTEMPTS = 200

mp.dps = DPS


@dataclass(frozen=True)
class Scale:
    name: str
    beta_sd: float
    se_low: float
    se_high: float


QT = Scale("qt", beta_sd=0.05, se_low=0.005, se_high=0.1)
# log-OR magnitudes for case-control cohorts.
BINARY = Scale("binary", beta_sd=0.3, se_low=0.03, se_high=0.6)


def dyadic(x: float) -> Fraction:
    """Round ``x`` to ``n * 2**e`` with ``|n| <= 2**MANTISSA_BITS``."""
    if x == 0.0:
        return Fraction(0)
    mantissa, exponent = math.frexp(x)
    n = round(mantissa * (1 << MANTISSA_BITS))
    return Fraction(n) * Fraction(2) ** (exponent - MANTISSA_BITS)


def exact_decimal(value: Fraction) -> str:
    """Exact fixed-notation decimal of a dyadic rational."""
    as_float = float(value)
    if Fraction(as_float) != value:
        raise ValueError(f"{value} is not exactly representable")
    if as_float == 0.0:
        return "0"
    return format(Decimal(as_float), "f")


def to_mpf(value: Fraction) -> mpf:
    return mpf(value.numerator) / value.denominator


def fmt(value: mpf | Fraction) -> str:
    if isinstance(value, Fraction):
        value = to_mpf(value)
    return mpmath.nstr(value, SIGNIFICANT_DIGITS, strip_zeros=False)


def normal_two_sided(z: mpf) -> mpf:
    return mpmath.erfc(abs(z) / mpmath.sqrt(2))


def chi2_sf(q: Fraction, df: int) -> mpf:
    if q == 0:
        return mpf(1)
    return mpmath.gammainc(mpf(df) / 2, to_mpf(q) / 2, mpmath.inf, regularized=True)


@dataclass(frozen=True)
class Pooled:
    beta: Fraction
    sum_w: Fraction

    @property
    def se(self) -> mpf:
        return mpmath.sqrt(1 / to_mpf(self.sum_w))

    @property
    def z(self) -> mpf:
        return to_mpf(self.beta) / self.se

    @property
    def p(self) -> mpf:
        return normal_two_sided(self.z)


def pool(betas: Sequence[Fraction], weights: Sequence[Fraction]) -> Pooled:
    sum_w = sum(weights, Fraction(0))
    sum_wb = sum((w * b for w, b in zip(weights, betas)), Fraction(0))
    return Pooled(beta=sum_wb / sum_w, sum_w=sum_w)


@dataclass(frozen=True)
class Evaluation:
    k: int
    fe: Pooled
    re: Pooled
    # |beta_FE| / (sum(w |beta|) / sum(w)): 1 when every beta has one sign.
    cancellation: Fraction
    tau2: Fraction
    dl_c: Fraction | None
    q_stat: Fraction | None
    q_p: mpf | None
    i2: Fraction | None

    @property
    def df(self) -> int:
        return self.k - 1

    def p_values(self) -> list[mpf]:
        out = [self.fe.p, self.re.p]
        if self.q_p is not None:
            out.append(self.q_p)
        return out


def evaluate(inputs: Sequence[tuple[Fraction, Fraction]]) -> Evaluation:
    betas = [b for b, _ in inputs]
    variances = [se * se for _, se in inputs]
    weights = [1 / v for v in variances]
    fe = pool(betas, weights)
    magnitude = (
        sum((w * abs(b) for w, b in zip(weights, betas)), Fraction(0)) / fe.sum_w
    )
    cancellation = abs(fe.beta) / magnitude if magnitude else Fraction(1)
    k = len(inputs)
    if k == 1:
        return Evaluation(
            k=k,
            fe=fe,
            re=fe,
            cancellation=cancellation,
            tau2=Fraction(0),
            dl_c=None,
            q_stat=None,
            q_p=None,
            i2=None,
        )
    df = k - 1
    q_stat = sum((w * (b - fe.beta) ** 2 for w, b in zip(weights, betas)), Fraction(0))
    i2 = max(Fraction(0), (q_stat - df) / q_stat) * 100 if q_stat > 0 else Fraction(0)
    sum_w_sq = sum((w * w for w in weights), Fraction(0))
    dl_c = fe.sum_w - sum_w_sq / fe.sum_w
    tau2 = max(Fraction(0), (q_stat - df) / dl_c)
    re = pool(betas, [1 / (v + tau2) for v in variances])
    return Evaluation(
        k=k,
        fe=fe,
        re=re,
        cancellation=cancellation,
        tau2=tau2,
        dl_c=dl_c,
        q_stat=q_stat,
        q_p=chi2_sf(q_stat, df),
        i2=i2,
    )


def in_forbidden_band(p: mpf) -> bool:
    low, high = FORBIDDEN_P_BAND
    return low <= p < high


Inputs = list[tuple[Fraction, Fraction]]
Builder = Callable[[random.Random], Inputs]
Accept = Callable[[Evaluation], bool]


def log_uniform(rng: random.Random, low: float, high: float) -> float:
    return math.exp(rng.uniform(math.log(low), math.log(high)))


def ses(rng: random.Random, scale: Scale, k: int) -> list[float]:
    return [log_uniform(rng, scale.se_low, scale.se_high) for _ in range(k)]


def quantize(betas: Sequence[float], se_values: Sequence[float]) -> Inputs:
    return [(dyadic(b), dyadic(s)) for b, s in zip(betas, se_values)]


def float_fe_beta(betas: Sequence[float], se_values: Sequence[float]) -> float:
    weights = [1.0 / (s * s) for s in se_values]
    return math.fsum(w * b for w, b in zip(weights, betas)) / math.fsum(weights)


def float_fe_z(betas: Sequence[float], se_values: Sequence[float]) -> float:
    weights = [1.0 / (s * s) for s in se_values]
    return float_fe_beta(betas, se_values) * math.sqrt(math.fsum(weights))


def z_for_p(p_target: str) -> float:
    target = mpf(p_target)
    return float(
        mpmath.findroot(
            lambda z: mpmath.log(normal_two_sided(z)) - mpmath.log(target), 30
        )
    )


def q_for_p(p_target: str, df: int) -> float:
    target = mpf(p_target)
    guess = mpf(df) + 2 * abs(mpmath.log(target))

    def objective(q: mpf) -> mpf:
        return mpmath.log(
            mpmath.gammainc(mpf(df) / 2, q / 2, mpmath.inf, regularized=True)
        ) - mpmath.log(target)

    return float(mpmath.findroot(objective, guess))


def random_case(scale: Scale, k: int) -> Builder:
    def build(rng: random.Random) -> Inputs:
        return quantize(
            [rng.gauss(0.0, scale.beta_sd) for _ in range(k)], ses(rng, scale, k)
        )

    return build


def homogeneous_case(scale: Scale, k: int) -> Builder:
    def build(rng: random.Random) -> Inputs:
        se_values = ses(rng, scale, k)
        mu = rng.gauss(0.0, scale.beta_sd)
        return quantize([mu + rng.gauss(0.0, 0.3 * s) for s in se_values], se_values)

    return build


def heterogeneous_case(scale: Scale, k: int) -> Builder:
    def build(rng: random.Random) -> Inputs:
        se_values = ses(rng, scale, k)
        mu = rng.gauss(0.0, scale.beta_sd)
        tau = 5.0 * sorted(se_values)[k // 2]
        return quantize([mu + rng.gauss(0.0, tau) for _ in range(k)], se_values)

    return build


def deep_tail_case(scale: Scale, k: int, q_p_target: str) -> Builder:
    """Heterogeneous cohorts scaled so the Cochran Q p-value lands near ``q_p_target``."""
    q_target = q_for_p(q_p_target, k - 1)

    def build(rng: random.Random) -> Inputs:
        se_values = ses(rng, scale, k)
        mu = rng.gauss(0.0, scale.beta_sd)
        deviations = [rng.gauss(0.0, 1.0) * s for s in se_values]
        center = float_fe_beta(deviations, se_values)
        q_unit = math.fsum(
            (d - center) ** 2 / (s * s) for d, s in zip(deviations, se_values)
        )
        stretch = math.sqrt(q_target / q_unit)
        return quantize([mu + stretch * d for d in deviations], se_values)

    return build


def se_spread_case(
    scale: Scale, k: int, spread: float, log_uniform_spread: bool
) -> Builder:
    """Heterogeneous cohorts whose SEs span ``spread`` (weights span ``spread**2``)."""

    def build(rng: random.Random) -> Inputs:
        base = log_uniform(rng, scale.se_low, scale.se_high)
        if log_uniform_spread:
            se_values = [base / spread, base] + [
                log_uniform(rng, base / spread, base) for _ in range(k - 2)
            ]
        else:
            se_values = [base / spread] + [
                base * rng.uniform(0.5, 2.0) for _ in range(k - 1)
            ]
        mu = rng.gauss(0.0, scale.beta_sd)
        return quantize([mu + rng.gauss(0.0, 3.0 * base) for _ in range(k)], se_values)

    return build


def identical_betas_case(scale: Scale, k: int) -> Builder:
    def build(rng: random.Random) -> Inputs:
        beta = rng.gauss(0.0, scale.beta_sd)
        return quantize([beta] * k, ses(rng, scale, k))

    return build


def zero_beta_case(scale: Scale, k: int, symmetric: bool) -> Builder:
    def build(rng: random.Random) -> Inputs:
        if symmetric:
            beta = abs(rng.gauss(0.0, scale.beta_sd))
            se = log_uniform(rng, scale.se_low, scale.se_high)
            return quantize([beta, -beta], [se, se])
        return quantize([0.0] * k, ses(rng, scale, k))

    return build


def target_z_case(scale: Scale, k: int, p_target: str) -> Builder:
    """Homogeneous cohorts scaled so the fixed-effect p lands near ``p_target``."""
    z_target = z_for_p(p_target)

    def build(rng: random.Random) -> Inputs:
        se_values = ses(rng, scale, k)
        mu = rng.choice([-1.0, 1.0]) * scale.beta_sd
        raw = [mu + rng.gauss(0.0, 0.3 * s) for s in se_values]
        stretch = z_target / abs(float_fe_z(raw, se_values))
        return quantize([stretch * b for b in raw], se_values)

    return build


def near_cancel_case(scale: Scale, k: int, residual: float) -> Builder:
    """Opposite-sign cohorts whose weighted sum cancels to ``residual * sum(w|beta|)/sum(w)``."""

    def build(rng: random.Random) -> Inputs:
        se_values = ses(rng, scale, k)
        raw = [rng.gauss(0.0, scale.beta_sd) for _ in range(k)]
        center = float_fe_beta(raw, se_values)
        centered = [b - center for b in raw]
        weights = [1.0 / (s * s) for s in se_values]
        magnitude = math.fsum(
            w * abs(b) for w, b in zip(weights, centered)
        ) / math.fsum(weights)
        return quantize([b + residual * magnitude for b in centered], se_values)

    return build


@dataclass(frozen=True)
class Spec:
    case_class: str
    label: str
    build: Builder
    accept: Accept


def specs_for(scale: Scale) -> list[Spec]:
    def always(_: Evaluation) -> bool:
        return True

    def homogeneous(ev: Evaluation) -> bool:
        assert ev.q_stat is not None
        return ev.q_stat <= Fraction(9, 10) * ev.df

    def heterogeneous(ev: Evaluation) -> bool:
        assert ev.q_stat is not None
        return ev.q_stat >= 2 * ev.df and ev.tau2 > 0

    def near_cancel(residual: float) -> Accept:
        def accept(ev: Evaluation) -> bool:
            return Fraction(residual) / 4 <= ev.cancellation <= Fraction(residual) * 4

        return accept

    def q_p_near(target: str) -> Accept:
        def accept(ev: Evaluation) -> bool:
            assert ev.q_p is not None
            return mpf(target) / 10 <= ev.q_p <= mpf(target) * 10 and ev.tau2 > 0

        return accept

    def p_between(low: str, high: str) -> Accept:
        def accept(ev: Evaluation) -> bool:
            return mpf(low) <= ev.fe.p <= mpf(high)

        return accept

    def p_below(bound: str) -> Accept:
        def accept(ev: Evaluation) -> bool:
            return ev.fe.p < mpf(bound)

        return accept

    def identical(ev: Evaluation) -> bool:
        return ev.q_stat == 0

    def zero(ev: Evaluation) -> bool:
        return ev.fe.beta == 0 and ev.re.beta == 0

    specs: list[Spec] = [
        Spec("single_study", "k1_a", random_case(scale, 1), always),
        Spec("single_study", "k1_b", random_case(scale, 1), always),
    ]
    specs += [
        Spec("random", f"k{k}", random_case(scale, k), always) for k in (2, 3, 10, 50)
    ]
    specs += [
        Spec("homogeneous", f"k{k}", homogeneous_case(scale, k), homogeneous)
        for k in (3, 10, 50)
    ]
    specs += [
        Spec("heterogeneous", f"k{k}", heterogeneous_case(scale, k), heterogeneous)
        for k in (2, 3, 10, 50)
    ]
    specs += [
        Spec(
            "heterogeneity_deep_tail",
            f"k{k}_qp{target}",
            deep_tail_case(scale, k, target),
            q_p_near(target),
        )
        for k, target in ((3, "1e-20"), (10, "1e-100"), (10, "1e-250"))
    ]
    specs += [
        Spec(
            "se_spread",
            f"k{k}_ratio{spread:.0e}{'_loguniform' if spread_log else ''}",
            se_spread_case(scale, k, spread, spread_log),
            heterogeneous,
        )
        for k, spread, spread_log in (
            (3, 1e2, False),
            (10, 1e4, False),
            (50, 1e6, False),
            (10, 1e6, True),
        )
    ]
    specs += [
        Spec("identical_betas", f"k{k}", identical_betas_case(scale, k), identical)
        for k in (2, 10)
    ]
    specs += [
        Spec(
            "zero_beta", "k3_all_zero", zero_beta_case(scale, 3, symmetric=False), zero
        ),
        Spec(
            "zero_beta", "k2_symmetric", zero_beta_case(scale, 2, symmetric=True), zero
        ),
    ]
    specs += [
        Spec(
            "extreme_z",
            f"k{k}",
            target_z_case(scale, k, "3e-300"),
            p_between("1e-300", "1e-298"),
        )
        for k in (2, 10)
    ]
    specs += [
        Spec(
            "p_below_floor",
            f"k{k}_p{target}",
            target_z_case(scale, k, target),
            p_below("1e-310"),
        )
        for k, target in ((2, "1e-320"), (10, "1e-400"))
    ]
    specs += [
        Spec(
            "near_cancel",
            f"k{k}_residual{residual:.0e}",
            near_cancel_case(scale, k, residual),
            near_cancel(residual),
        )
        for k, residual in ((2, 1e-3), (3, 1e-4), (10, 1e-5))
    ]
    return specs


def build_case(rng: random.Random, scale: Scale, spec: Spec) -> dict:
    for _ in range(MAX_ATTEMPTS):
        inputs = spec.build(rng)
        if len(inputs) > MAX_COHORTS:
            raise ValueError(f"{spec.label}: k={len(inputs)} exceeds MAX_COHORTS")
        if any(se <= 0 for _, se in inputs):
            continue
        ev = evaluate(inputs)
        if spec.accept(ev) and not any(in_forbidden_band(p) for p in ev.p_values()):
            return render_case(
                f"{scale.name}_{spec.case_class}_{spec.label}",
                spec.case_class,
                scale,
                inputs,
                ev,
            )
    raise RuntimeError(
        f"{scale.name}/{spec.case_class}/{spec.label}: no accepted draw in {MAX_ATTEMPTS}"
    )


def render_case(
    case_id: str, case_class: str, scale: Scale, inputs: Inputs, ev: Evaluation
) -> dict:
    het: dict[str, str | int | None]
    if ev.q_stat is None:
        het = {"df": 0, "q_stat": None, "q_p": None, "i2": None}
    else:
        assert ev.q_p is not None and ev.i2 is not None
        het = {
            "df": len(inputs) - 1,
            "q_stat": fmt(ev.q_stat),
            "q_p": fmt(ev.q_p),
            "i2": fmt(ev.i2),
        }
    return {
        "id": case_id,
        "class": case_class,
        "scale": scale.name,
        "inputs": [
            {"beta": exact_decimal(b), "se": exact_decimal(se)} for b, se in inputs
        ],
        "fe": {
            "beta": fmt(ev.fe.beta),
            "se": fmt(ev.fe.se),
            "z": fmt(ev.fe.z),
            "p": fmt(ev.fe.p),
            "sum_w": fmt(ev.fe.sum_w),
        },
        "re": {
            "beta": fmt(ev.re.beta),
            "se": fmt(ev.re.se),
            "z": fmt(ev.re.z),
            "p": fmt(ev.re.p),
            "tau2": fmt(ev.tau2),
            "dl_c": None if ev.dl_c is None else fmt(ev.dl_c),
        },
        "het": het,
    }


def generate() -> str:
    rng = random.Random(SEED)
    cases = [
        build_case(rng, scale, spec)
        for scale in (QT, BINARY)
        for spec in specs_for(scale)
    ]
    document = {
        "generator": GENERATOR,
        "seed": SEED,
        "mpmath_version": mpmath.__version__,
        "dps": DPS,
        "significant_digits": SIGNIFICANT_DIGITS,
        "inputs": "per-cohort beta and se are dyadic rationals n * 2^e, |n| <= 2^20, written as exact decimals",
        "formulas": {
            "fixed_effect": "inverse-variance weighted: w = 1/se^2, beta = sum(w beta)/sum(w), "
            "se = sqrt(1/sum(w)), z = beta/se, p = erfc(|z|/sqrt(2))",
            "cochran_q": "Cochran (1954): Q = sum w (beta_i - beta_FE)^2, df = k - 1, "
            "q_p = regularized upper incomplete gamma(df/2, Q/2)",
            "i2": "Higgins and Thompson (2002): I2 = max(0, (Q - df)/Q) * 100, 0 when Q = 0",
            "dersimonian_laird": "DerSimonian and Laird (1986): c = sum(w) - sum(w^2)/sum(w), "
            "tau2 = max(0, (Q - df)/c), w* = 1/(se^2 + tau2); heterogeneity uses the fixed-effect beta",
            "single_study": "k = 1: het fields null, tau2 = 0, random effects equal fixed effect",
        },
        "cases": cases,
    }
    return json.dumps(document, indent=1) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero if the checked-in file differs",
    )
    args = parser.parse_args()
    rendered = generate()
    if args.check:
        current = OUTPUT.read_text() if OUTPUT.exists() else ""
        if current != rendered:
            print(
                f"{OUTPUT.relative_to(ROOT)} is stale; rerun without --check",
                file=sys.stderr,
            )
            return 1
        print(f"{OUTPUT.relative_to(ROOT)} is up to date")
        return 0
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(rendered)
    print(f"wrote {OUTPUT.relative_to(ROOT)} ({len(rendered)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

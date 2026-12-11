"""Tier 1 forward-error bounds, mirrored from the in-crate gate.

Every function here is a transcription of the Rust function of the same name
and must change with it:

- ``crates/empiroar-gwas/src/meta/precision_bounds.rs``: ``beta_bound``,
  ``se_rel_bound``, ``q_stat_bound``, ``dl_c_rel_bound``, ``tau2_bound``,
  ``weighted_abs_beta``, ``min_variance``;
- ``crates/empiroar-gwas/src/meta/mp_reference_tests.rs``: ``ERFC_BUDGET``,
  ``GAMMA_UR_BUDGET``, ``z_bound``, ``p_bound``, ``q_p_bound``, ``i2_bound``,
  ``Bounds::for_case`` (here :func:`case_bounds`) and the ``f32`` measurement
  (here :func:`f32_check`).

The derivations live on the Rust side. The two budgets are measured there,
not derived. :func:`check_golden` keeps the transcription honest: it evaluates
:func:`case_bounds` on every case of ``mp/expected.json`` and compares the
result to ``mp/bounds.json``, which a Rust test keeps equal to
``Bounds::for_case`` on the same cases.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from meta_oracle import REPO_ROOT

EPS = 2.0**-52
U = EPS / 2
ERFC_BUDGET = 16 * EPS
GAMMA_UR_BUDGET = 2e-13
P_FLOOR = 1e-308
MP_DIR = REPO_ROOT / "crates/empiroar-gwas/tests/meta_reference/mp"
# Both sides evaluate the same IEEE operations; the slack only absorbs a
# last-bit difference between two libm builds of ``expm1``.
GOLDEN_REL_TOL = 4 * EPS


def weighted_abs_beta(inputs: Sequence[tuple[float, float]], tau2: float) -> float:
    sum_w = sum_wb = 0.0
    for beta, se in inputs:
        w = 1.0 / (se * se + tau2)
        sum_w += w
        sum_wb += w * abs(beta)
    return sum_wb / sum_w


def min_variance(inputs: Sequence[tuple[float, float]], tau2: float) -> float:
    return min(se * se + tau2 for _, se in inputs)


def beta_bound(k: int, delta: float, s: float) -> float:
    return ((2 * k + 8) * U + 2.0 * delta) * s


def se_rel_bound(k: int, delta: float) -> float:
    return (k + 4) * U + delta / 2.0


def q_stat_bound(k: int, q: float, sum_w: float, beta_abs: float) -> float:
    shift = sum_w * beta_abs * beta_abs
    return shift + (k + 6) * U * (q + shift)


def dl_c_rel_bound(k: int) -> float:
    return (2 * k + 8) * U


def tau2_bound(q_stat: float, df: int, c: float, c_rel: float, dq: float) -> float:
    if q_stat + dq < df:
        return 0.0
    t = (q_stat - df) / c
    return dq / c + abs(t) * (c_rel + 3.0 * U)


def z_bound(beta_abs: float, se_rel: float, se: float, z: float) -> float:
    return beta_abs / se + abs(z) * (se_rel + 2.0 * U)


def p_bound(p: float, z: float, z_abs: float) -> float | None:
    """``None``: the reference is below ``P_FLOOR`` and the output must equal it."""
    if p < P_FLOOR:
        return None
    propagated = math.expm1((abs(z) + 1.0) * (z_abs + 2.0 * U * abs(z)))
    return p * (propagated + ERFC_BUDGET + U)


def q_p_bound(df: int, q_stat: float, q_p: float, dq: float) -> float | None:
    if q_p < P_FLOOR:
        return None
    if df >= 2:
        log_sensitivity = dq / 2.0
    else:
        log_sensitivity = (
            dq / 2.0 + math.sqrt(q_stat + dq) - math.sqrt(max(0.0, q_stat - dq))
        )
    return q_p * (math.expm1(log_sensitivity) + GAMMA_UR_BUDGET + U)


def i2_bound(df: int, q_stat: float, i2: float, dq: float) -> float:
    if q_stat + dq < df:
        return 0.0
    return 100.0 * df * dq / (q_stat * (q_stat - dq)) + 4.0 * U * i2


@dataclass(frozen=True)
class Reference:
    """The exact evaluation of one variant, as correctly rounded doubles."""

    inputs: tuple[tuple[float, float], ...]
    fe_beta: float
    fe_se: float
    fe_z: float
    fe_p: float
    re_beta: float
    re_se: float
    re_z: float
    re_p: float
    sum_w: float
    tau2: float
    dl_c: float | None
    q_stat: float | None
    q_p: float | None
    i2: float | None

    @property
    def k(self) -> int:
        return len(self.inputs)


@dataclass(frozen=True)
class Bounds:
    fe_beta: float
    fe_se_rel: float
    fe_z: float
    fe_p: float | None
    tau2: float
    re_beta: float
    re_se_rel: float
    re_z: float
    re_p: float | None
    q_p: float | None
    i2: float


def case_bounds(ref: Reference) -> Bounds:
    k = ref.k
    fe_beta = beta_bound(k, 0.0, weighted_abs_beta(ref.inputs, 0.0))
    fe_se_rel = se_rel_bound(k, 0.0)
    fe_z = z_bound(fe_beta, fe_se_rel, ref.fe_se, ref.fe_z)
    tau2, q_p, i2 = 0.0, None, 0.0
    if ref.q_stat is not None:
        assert ref.dl_c is not None and ref.q_p is not None and ref.i2 is not None
        df = k - 1
        dq = q_stat_bound(k, ref.q_stat, ref.sum_w, fe_beta)
        tau2 = tau2_bound(ref.q_stat, df, ref.dl_c, dl_c_rel_bound(k), dq)
        q_p = q_p_bound(df, ref.q_stat, ref.q_p, dq)
        i2 = i2_bound(df, ref.q_stat, ref.i2, dq)
    delta = tau2 / min_variance(ref.inputs, ref.tau2)
    re_beta = beta_bound(k, delta, weighted_abs_beta(ref.inputs, ref.tau2))
    re_se_rel = se_rel_bound(k, delta)
    re_z = z_bound(re_beta, re_se_rel, ref.re_se, ref.re_z)
    return Bounds(
        fe_beta=fe_beta,
        fe_se_rel=fe_se_rel,
        fe_z=fe_z,
        fe_p=p_bound(ref.fe_p, ref.fe_z, fe_z),
        tau2=tau2,
        re_beta=re_beta,
        re_se_rel=re_se_rel,
        re_z=re_z,
        re_p=p_bound(ref.re_p, ref.re_z, re_z),
        q_p=q_p,
        i2=i2,
    )


def _optional(x: str | None) -> float | None:
    return None if x is None else float(x)


def reference_from_expected(case: dict) -> Reference:
    """A case of ``mp/expected.json``, its decimals parsed to correctly rounded
    doubles as the Rust gate parses them."""
    fe, re, het = case["fe"], case["re"], case["het"]
    return Reference(
        inputs=tuple((float(i["beta"]), float(i["se"])) for i in case["inputs"]),
        fe_beta=float(fe["beta"]),
        fe_se=float(fe["se"]),
        fe_z=float(fe["z"]),
        fe_p=float(fe["p"]),
        re_beta=float(re["beta"]),
        re_se=float(re["se"]),
        re_z=float(re["z"]),
        re_p=float(re["p"]),
        sum_w=float(fe["sum_w"]),
        tau2=float(re["tau2"]),
        dl_c=_optional(re["dl_c"]),
        q_stat=_optional(het["q_stat"]),
        q_p=_optional(het["q_p"]),
        i2=_optional(het["i2"]),
    )


def check_golden(mp_dir: Path = MP_DIR) -> list[str]:
    """Disagreements between :func:`case_bounds` and the Rust-written
    ``bounds.json`` over the cases of ``expected.json``; empty when they agree."""
    expected = json.loads((mp_dir / "expected.json").read_text())["cases"]
    golden = json.loads((mp_dir / "bounds.json").read_text())["cases"]
    failures = []
    if sorted(golden) != sorted(c["id"] for c in expected):
        failures.append("bounds.json and expected.json list different cases")
    for case in expected:
        want = golden.get(case["id"])
        if want is None:
            continue
        got = asdict(case_bounds(reference_from_expected(case)))
        if sorted(got) != sorted(want):
            failures.append(f"{case['id']}: fields {sorted(got)} vs {sorted(want)}")
            continue
        for name, rust in want.items():
            ours = got[name]
            if (ours is None) != (rust is None):
                failures.append(f"{case['id']}.{name}: {ours} here, {rust} in Rust")
            elif ours is not None and abs(ours - rust) > GOLDEN_REL_TOL * abs(rust):
                failures.append(f"{case['id']}.{name}: {ours!r} here, {rust!r} in Rust")
    return failures


def f32_bits(x: float) -> int:
    return struct.unpack("<i", struct.pack("<f", x))[0]


def ulps_f32(a: float, b: float) -> int:
    def ordered(x: float) -> int:
        bits = f32_bits(x)
        return bits if bits >= 0 else -(2**31) - bits

    return abs(ordered(a) - ordered(b))


@dataclass(frozen=True)
class Check:
    """One gated cell: ``error <= bound`` in ``unit``."""

    passed: bool
    error: float
    bound: float
    unit: str
    rel: float
    ulps: int | None = None


def rel_error(got: float, reference: float) -> float:
    if math.isnan(got) or math.isnan(reference):
        return 0.0 if math.isnan(got) and math.isnan(reference) else math.inf
    err = abs(got - reference)
    return err if reference == 0.0 else err / abs(reference)


def f32_check(got: float, reference_f32: float, f64_bound: float) -> Check:
    """Written ``f32`` column against the correctly rounded reference: 1 ULP,
    or the absolute ``f64`` bound grown by the ``f32`` rounding at a zero
    reference."""
    ulps = ulps_f32(got, reference_f32)
    rel = rel_error(got, reference_f32)
    if reference_f32 == 0.0:
        bound = f64_bound * (1.0 + 2.0**-24) + 2.0**-150
        return Check(abs(got) <= bound, abs(got), bound, "abs", rel, ulps)
    return Check(ulps <= 1, float(ulps), 1.0, "f32 ulp", rel, ulps)


def f64_check(got: float, reference: float, bound: float) -> Check:
    err = abs(got - reference)
    return Check(err <= bound, err, bound, "abs", rel_error(got, reference))


def p_check(got: float, reference: float, bound: float | None) -> Check:
    if bound is None:
        return Check(got == P_FLOOR, abs(got - P_FLOOR), 0.0, "== P_FLOOR", 0.0)
    return f64_check(got, reference, bound)


def nan_check(got: float) -> Check:
    return Check(math.isnan(got), 0.0 if math.isnan(got) else math.inf, 0.0, "NaN", 0.0)

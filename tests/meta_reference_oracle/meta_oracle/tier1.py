"""Tier 1: every written meta row against a 50-digit evaluation of its inputs.

The evaluation is ``refresh_mp_reference.evaluate`` (exact rationals, mpmath
at 50 digits) on the cohort rows the fixture says replay must pool. The gates
are the in-crate ones (see :mod:`meta_oracle.bounds`): written ``f32``
columns within 1 ``f32`` ULP of the correctly rounded reference, p-values and
heterogeneity within the derived bounds plus the measured library budgets.

The row set and the per-row bookkeeping columns are checked exactly.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction

import refresh_mp_reference as mpr
from mpmath import mpf

from meta_oracle import bounds as b
from meta_oracle.cases import MetaCase, MetaOutput, RowKey
from meta_oracle.fixture import EXCLUSION_COUNTER, CohortRow, Fixture, Variant

NUMERIC = ("meta_beta", "meta_se", "meta_z", "meta_p_value", "meta_q", "meta_i2")


def exact(x: mpf | Fraction) -> Fraction:
    if isinstance(x, Fraction):
        return x
    # mpmath 1.3.0 returns the mantissa of `man_exp` unsigned.
    man, exp = x.man_exp
    value = Fraction(man) * Fraction(2) ** exp
    return -value if x < 0 else value


def to_double(x: mpf) -> float:
    """``x`` correctly rounded to ``double``. Below ``2**-1075`` (half the
    smallest subnormal) that is 0, decided without building ``2**exp``, whose
    exponent reaches ``-1e12`` for the tail of a large-SE-spread variant."""
    man, exp = x.man_exp
    if man and exp + man.bit_length() <= -1075:
        return math.copysign(0.0, x)
    return float(exact(x))


def round_f32(x: Fraction) -> float:
    """``x`` correctly rounded (half to even) to ``f32``; normal range only."""
    if x == 0:
        return 0.0
    a = abs(x)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    step = Fraction(2) ** (max(e, -126) - 23)
    out = float(round(a / step) * step)
    return out if x > 0 else -out


@dataclass(frozen=True)
class Expected:
    key: RowKey
    variant: Variant
    pooled: tuple[CohortRow, ...]
    ref: b.Reference
    fe_f32: tuple[float, float, float]
    re_f32: tuple[float, float, float]


F32Triple = tuple[float, float, float]


def evaluate(
    inputs: Sequence[tuple[Fraction, Fraction]],
) -> tuple[b.Reference, F32Triple, F32Triple]:
    ev = mpr.evaluate(inputs)
    fe = (exact(ev.fe.beta), exact(ev.fe.se), exact(ev.fe.z))
    re = (exact(ev.re.beta), exact(ev.re.se), exact(ev.re.z))
    ref = b.Reference(
        inputs=tuple((float(beta), float(se)) for beta, se in inputs),
        fe_beta=float(fe[0]),
        fe_se=float(fe[1]),
        fe_z=float(fe[2]),
        fe_p=to_double(ev.fe.p),
        re_beta=float(re[0]),
        re_se=float(re[1]),
        re_z=float(re[2]),
        re_p=to_double(ev.re.p),
        sum_w=float(ev.fe.sum_w),
        tau2=float(ev.tau2),
        dl_c=None if ev.dl_c is None else float(ev.dl_c),
        q_stat=None if ev.q_stat is None else float(ev.q_stat),
        q_p=None if ev.q_p is None else to_double(ev.q_p),
        i2=None if ev.i2 is None else float(ev.i2),
    )
    return ref, tuple(map(round_f32, fe)), tuple(map(round_f32, re))


def expected_rows(fixture: Fixture, case: MetaCase) -> dict[RowKey, Expected]:
    cohorts = case.resolved_cohorts(fixture.cohorts)
    out = {}
    for v in fixture.variants:
        pooled = v.pooled(cohorts)
        if len(pooled) < case.gate:
            continue
        ref, fe_f32, re_f32 = evaluate([(r.beta, r.se) for r in pooled])
        key = (v.phenotype, v.chrom, v.variant_id)
        out[key] = Expected(key, v, tuple(pooled), ref, fe_f32, re_f32)
    return out


def expected_counters(fixture: Fixture, case: MetaCase) -> dict[str, int]:
    cohorts = set(case.resolved_cohorts(fixture.cohorts))
    rows = expected_rows(fixture, case)
    dropped = {name: 0 for name in set(EXCLUSION_COUNTER.values()) if name}
    skipped = 0
    for v in fixture.variants:
        n = len(v.pooled(case.resolved_cohorts(fixture.cohorts)))
        skipped += 0 < n < case.gate
        for r in v.rows:
            counter = EXCLUSION_COUNTER.get(r.excluded or "")
            if counter and r.cohort in cohorts:
                dropped[counter] += 1
    return {
        "n_meta_records": len(rows),
        "n_variants_skipped_min_cohorts": skipped,
        **dropped,
        "n_dropped_no_allele": 0,
        "n_allele_mismatch": 0,
        "n_heterogeneity_computed": len(rows),
        "n_heterogeneity_undefined_low_k": 0,
        "n_heterogeneity_undefined_invalid_numeric": 0,
    }


def bookkeeping(
    e: Expected, case: MetaCase, cohorts: tuple[str, ...]
) -> dict[str, object]:
    by_cohort = {r.cohort: r for r in e.pooled}
    direction = "".join(
        "?" if c not in by_cohort else "+" if by_cohort[c].beta >= 0 else "-"
        for c in cohorts
    )
    types = sorted({r.regression_type for r in e.pooled})

    def total(name: str) -> int:
        return sum(getattr(r, name) for r in e.pooled)

    return {
        "position": e.variant.position,
        "meta_method": case.method,
        "n_studies": len(e.pooled),
        "direction": direction,
        "cohorts_included": ",".join(c for c in cohorts if c in by_cohort),
        "regression_types": ",".join(types),
        "consistent_test_type": len(types) == 1,
        "meta_mcc": min(r.min_cell_count for r in e.pooled),
        "meta_mac": min(min(r.n_alt_alleles, r.n_ref_alleles) for r in e.pooled),
        "n_samples_total": total("n_samples"),
        "n_cases_total": total("n_cases"),
        "n_controls_total": total("n_controls"),
        "n_alt_alleles_total": total("n_alt_alleles"),
        "n_ref_alleles_total": total("n_ref_alleles"),
    }


def numeric_checks(e: Expected, row: dict, random_effects: bool) -> dict[str, b.Check]:
    ref, bd = e.ref, b.case_bounds(e.ref)
    if random_effects:
        f32s, se, p = e.re_f32, ref.re_se, ref.re_p
        beta_bd, se_rel, z_bd, p_bd = bd.re_beta, bd.re_se_rel, bd.re_z, bd.re_p
    else:
        f32s, se, p = e.fe_f32, ref.fe_se, ref.fe_p
        beta_bd, se_rel, z_bd, p_bd = bd.fe_beta, bd.fe_se_rel, bd.fe_z, bd.fe_p
    checks = {
        "meta_beta": b.f32_check(row["meta_beta"], f32s[0], beta_bd),
        "meta_se": b.f32_check(row["meta_se"], f32s[1], se_rel * se),
        "meta_z": b.f32_check(row["meta_z"], f32s[2], z_bd),
        "meta_p_value": b.p_check(row["meta_p_value"], p, p_bd),
    }
    if ref.q_stat is None:
        checks["meta_q"] = b.nan_check(row["meta_q"])
        checks["meta_i2"] = b.nan_check(row["meta_i2"])
    else:
        checks["meta_q"] = b.p_check(row["meta_q"], ref.q_p, bd.q_p)
        checks["meta_i2"] = b.f64_check(row["meta_i2"], ref.i2, bd.i2)
    return checks


@dataclass
class ColumnStats:
    rows: int = 0
    passed: int = 0
    floored: int = 0
    max_ulps: int = 0
    max_rel: float = 0.0
    max_ratio: float = 0.0

    def add(self, check: b.Check) -> None:
        self.rows += 1
        self.passed += check.passed
        self.floored += check.unit == "== P_FLOOR"
        if check.ulps is not None:
            self.max_ulps = max(self.max_ulps, check.ulps)
        if math.isfinite(check.rel):
            self.max_rel = max(self.max_rel, check.rel)
        if check.bound > 0 and math.isfinite(check.error):
            self.max_ratio = max(self.max_ratio, check.error / check.bound)


@dataclass
class Tier1Result:
    case: MetaCase
    expected: int
    written: int
    columns: dict[str, ColumnStats] = field(default_factory=dict)
    exact_fields: int = 0
    failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures


def compare(fixture: Fixture, case: MetaCase, output: MetaOutput) -> Tier1Result:
    expected = expected_rows(fixture, case)
    cohorts = case.resolved_cohorts(fixture.cohorts)
    result = Tier1Result(case, expected=len(expected), written=len(output.rows))
    result.columns = {name: ColumnStats() for name in NUMERIC}
    for key in sorted(set(output.rows) - set(expected)):
        result.failures.append(
            f"{key}: written, but fewer than {case.gate} cohorts pool it"
        )
    for key in sorted(set(expected) - set(output.rows)):
        e = expected[key]
        result.failures.append(
            f"{key} ({e.variant.case_class}): {len(e.pooled)} cohorts pool it, no row written"
        )
    for key in sorted(set(expected) & set(output.rows)):
        e, row = expected[key], output.rows[key]
        for name, want in bookkeeping(e, case, cohorts).items():
            result.exact_fields += 1
            if row[name] != want:
                result.failures.append(
                    f"{key} {name}: written {row[name]!r}, expected {want!r}"
                )
        for name, check in numeric_checks(e, row, case.random_effects).items():
            result.columns[name].add(check)
            if not check.passed:
                result.failures.append(
                    f"{key} ({e.variant.case_class}) {name}: written {row[name]!r}, "
                    f"error {check.error:.3e} {check.unit} > bound {check.bound:.3e} "
                    f"(rel {check.rel:.3e})"
                )
    spec = output.sidecar.get("analysis_specific", {})
    if spec.get("cohorts") != list(cohorts):
        result.failures.append(
            f"sidecar cohorts {spec.get('cohorts')!r}, expected {list(cohorts)!r}"
        )
    for name, want in expected_counters(fixture, case).items():
        result.exact_fields += 1
        if spec.get(name) != want:
            result.failures.append(
                f"sidecar {name}: {spec.get(name)!r}, expected {want}"
            )
    return result

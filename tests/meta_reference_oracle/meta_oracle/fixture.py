"""Synthetic multi-cohort GWAS rows with exact, ``f32``-representable inputs.

Each variant is one case drawn with the builders and acceptance predicates of
``refresh_mp_reference.py`` / ``refresh_plink_reference.py``: per-cohort beta
and SE are dyadic rationals with a 20-bit mantissa, exact in ``f32`` (the GWAS
``beta`` / ``standard_error`` type), in ``double`` and as a finite decimal.

Some variants carry an extra row that replay must not pool. Each such row
states why (``CohortRow.excluded``); the expectation is the fixture's, not a
re-derivation of the reader's classification.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction

import refresh_mp_reference as mpr
import refresh_plink_reference as rpr
from mpmath import mpf

SEED = 20261030
# Declaration order differs from alphabetical, so a reader that kept file or
# declaration order instead of the alphabetical default slot order would
# render direction strings in a different order.
COHORTS = ("EUR", "AFR", "SAS", "EAS", "AMR")
CHROMS = ("1", "2")
PHENOTYPES = {"qt": "ldl_qt", "binary": "t2d_bt"}
ALLELES = (("A", "G"), ("C", "T"), ("G", "A"), ("T", "C"))
MAX_ATTEMPTS = 400
# Reference p-values here are neither clearly below P_FLOOR (1e-308, where the
# output must be exactly the floor) nor in the relative-gate range.
P_REJECT_BAND = (mpf("5e-309"), mpf("1e-300"))

Inputs = list[tuple[Fraction, Fraction]]


@dataclass(frozen=True)
class CohortRow:
    cohort: str
    beta: Fraction | None
    se: Fraction | None
    p_value: float | None
    regression_type: str
    n_samples: int
    n_cases: int
    n_controls: int
    n_alt_alleles: int
    n_ref_alleles: int
    n_alt_cases: int
    n_alt_controls: int
    n_ref_cases: int
    n_ref_controls: int
    min_cell_count: int
    error_kind: str | None = None
    excluded: str | None = None


@dataclass(frozen=True)
class Variant:
    variant_id: str
    chrom: str
    position: int
    a1: str
    a2: str
    phenotype: str
    trait: str
    case_class: str
    rows: tuple[CohortRow, ...]

    def pooled(self, cohorts: Sequence[str]) -> list[CohortRow]:
        """Rows replay must pool, restricted to ``cohorts``, in that order."""
        by_cohort = {r.cohort: r for r in self.rows if r.excluded is None}
        return [by_cohort[c] for c in cohorts if c in by_cohort]


@dataclass(frozen=True)
class Fixture:
    cohorts: tuple[str, ...]
    variants: tuple[Variant, ...]

    def excluded_rows(self) -> int:
        return sum(1 for v in self.variants for r in v.rows if r.excluded)


@dataclass(frozen=True)
class Spec:
    case_class: str
    build: Callable[[random.Random], Inputs]
    accept: Callable[[mpr.Evaluation], bool]


def p_below(bound: str) -> Callable[[mpr.Evaluation], bool]:
    return lambda ev: ev.fe.p < mpf(bound)


def dominant_weight_case(scale: mpr.Scale, k: int) -> Callable[[random.Random], Inputs]:
    """Identical betas, one SE ``2**-30`` times the others: weights ``2**60``
    apart, where ``W - sum(w^2)/W`` rounds to 0 in ``double``. The beta is on
    the dominant SE's scale so ``|z|`` stays printable."""

    def build(rng: random.Random) -> Inputs:
        se_values = mpr.ses(rng, scale, k)
        se_values[0] = math.ldexp(se_values[0], -30)
        return mpr.quantize([rng.gauss(0.0, 3.0 * se_values[0])] * k, se_values)

    return build


def specs(scale: mpr.Scale) -> list[Spec]:
    always = rpr.always
    out = [Spec("single_study", mpr.random_case(scale, 1), always) for _ in range(4)]
    for k in range(2, len(COHORTS) + 1):
        out += [Spec("random", mpr.random_case(scale, k), always) for _ in range(3)]
        out += [
            Spec("heterogeneous", mpr.heterogeneous_case(scale, k), rpr.heterogeneous)
            for _ in range(2)
        ]
    for k in (3, 5):
        out += [
            Spec("homogeneous", mpr.homogeneous_case(scale, k), rpr.homogeneous)
            for _ in range(2)
        ]
    for k, spread in ((3, 1e1), (5, 3e1), (3, 1e3), (4, 1e4), (5, 1e5), (5, 1e6)):
        out += [
            Spec(
                "se_spread",
                mpr.se_spread_case(scale, k, spread, False),
                rpr.heterogeneous,
            )
            for _ in range(2)
        ]
    q_target = "1e-20"
    out += [
        Spec(
            "heterogeneity_deep_tail",
            mpr.deep_tail_case(scale, 3, q_target),
            lambda ev: (
                ev.q_p is not None
                and mpf(q_target) / 10 <= ev.q_p <= mpf(q_target) * 10
            ),
        ),
        Spec("identical_betas", mpr.identical_betas_case(scale, 2), rpr.identical),
        Spec("identical_betas", mpr.identical_betas_case(scale, 4), rpr.identical),
        Spec("dominant_weight", dominant_weight_case(scale, 2), rpr.identical),
        Spec("dominant_weight", dominant_weight_case(scale, 4), rpr.identical),
        Spec("zero_beta", mpr.zero_beta_case(scale, 3, symmetric=False), rpr.zero),
        Spec("zero_beta", mpr.zero_beta_case(scale, 2, symmetric=True), rpr.zero),
        Spec(
            "extreme_z",
            mpr.target_z_case(scale, 2, "1e-100"),
            rpr.p_between("1e-101", "1e-99"),
        ),
        Spec(
            "extreme_z",
            mpr.target_z_case(scale, 3, "1e-250"),
            rpr.p_between("1e-251", "1e-249"),
        ),
        Spec(
            "p_subnormal",
            mpr.target_z_case(scale, 1, "2e-309"),
            rpr.p_between("5e-310", "4e-309"),
        ),
        Spec(
            "p_subnormal",
            mpr.target_z_case(scale, 3, "2e-309"),
            rpr.p_between("5e-310", "4e-309"),
        ),
        Spec("p_zero", mpr.target_z_case(scale, 1, "1e-320"), p_below("3e-310")),
        Spec("p_zero", mpr.target_z_case(scale, 2, "1e-320"), p_below("3e-310")),
        Spec("p_zero", mpr.target_z_case(scale, 4, "1e-400"), p_below("3e-310")),
        Spec(
            "near_cancel",
            mpr.near_cancel_case(scale, 3, 1e-3),
            lambda ev: Fraction(1, 4000) <= ev.cancellation <= Fraction(4, 1000),
        ),
    ]
    return out


def rejected(ev: mpr.Evaluation) -> bool:
    low, high = P_REJECT_BAND
    return any(low <= p < high for p in ev.p_values())


def draw(rng: random.Random, spec: Spec) -> Inputs:
    for _ in range(MAX_ATTEMPTS):
        inputs = spec.build(rng)
        if any(s <= 0 for _, s in inputs):
            continue
        ev = mpr.evaluate(inputs)
        if spec.accept(ev) and not rejected(ev):
            return inputs
    raise RuntimeError(f"{spec.case_class}: no accepted draw in {MAX_ATTEMPTS}")


def counts(rng: random.Random, cohort_idx: int, binary: bool) -> dict[str, int]:
    n = 1000 + 250 * cohort_idx
    alt = rng.randint(40, n)
    out = {
        "n_samples": n,
        "n_alt_alleles": alt,
        "n_ref_alleles": 2 * n - alt,
        "n_cases": 0,
        "n_controls": 0,
        "n_alt_cases": 0,
        "n_alt_controls": 0,
        "n_ref_cases": 0,
        "n_ref_controls": 0,
        "min_cell_count": 0,
    }
    if binary:
        cases = n // 4
        alt_cases = alt * cases // n
        cells = {
            "n_cases": cases,
            "n_controls": n - cases,
            "n_alt_cases": alt_cases,
            "n_alt_controls": alt - alt_cases,
            "n_ref_cases": 2 * cases - alt_cases,
            "n_ref_controls": 2 * (n - cases) - (alt - alt_cases),
        }
        cells["min_cell_count"] = min(
            cells[k]
            for k in ("n_alt_cases", "n_alt_controls", "n_ref_cases", "n_ref_controls")
        )
        out.update(cells)
    return out


def two_sided(beta: Fraction, se: Fraction) -> float:
    return math.erfc(abs(float(beta) / float(se)) / math.sqrt(2))


def pooled_row(
    rng: random.Random, cohort: int, beta: Fraction, se: Fraction, binary: bool
) -> CohortRow:
    kind = (
        rng.choice(("ScoreTest", "LogisticRegression"))
        if binary
        else "LinearRegression"
    )
    return CohortRow(
        cohort=COHORTS[cohort],
        beta=beta,
        se=se,
        p_value=two_sided(beta, se),
        regression_type=kind,
        **counts(rng, cohort, binary),
    )


NULL_HEADLINE = "n_dropped_null_headline"
NO_USABLE_SE = "n_dropped_no_usable_se"
# The meta sidecar counter each excluded row increments; a null beta has none.
EXCLUSION_COUNTER = {
    "null p_value (non-finite headline)": NULL_HEADLINE,
    "error_kind describes the terminal test (null headline)": NULL_HEADLINE,
    "unrecognized error_kind": NULL_HEADLINE,
    "null standard_error": NO_USABLE_SE,
    "null beta": None,
}

# (excluded reason, regression_type, error_kind, beta present, se present, p present)
QT_EXCLUSIONS = (
    ("null p_value (non-finite headline)", "LinearRegression", None, True, True, False),
    ("null beta", "LinearRegression", None, False, True, True),
    ("null standard_error", "LinearRegression", None, True, False, True),
)
BINARY_EXCLUSIONS = (
    (
        "error_kind describes the terminal test (null headline)",
        "ScoreTest",
        "firth_null_model_unavailable",
        True,
        True,
        False,
    ),
    ("unrecognized error_kind", "ScoreTest", "not_a_gwas_error_kind", True, True, True),
    ("null standard_error", "LogisticRegression", None, True, False, True),
)


def excluded_row(
    rng: random.Random, cohort: int, binary: bool, which: int, scale: mpr.Scale
) -> CohortRow:
    reason, kind, error_kind, has_beta, has_se, has_p = (
        BINARY_EXCLUSIONS if binary else QT_EXCLUSIONS
    )[which % 3]
    # Heavy and far from the pooled effect: pooling it by mistake moves every column.
    beta = mpr.dyadic(rng.choice((-1, 1)) * 8 * scale.beta_sd)
    se = mpr.dyadic(scale.se_low / 2)
    return CohortRow(
        cohort=COHORTS[cohort],
        beta=beta if has_beta else None,
        se=se if has_se else None,
        p_value=two_sided(beta, se) if has_p else None,
        regression_type=kind,
        error_kind=error_kind,
        excluded=reason,
        **counts(rng, cohort, binary),
    )


def build() -> Fixture:
    rng = random.Random(SEED)
    variants: list[Variant] = []
    for trait, scale in (("qt", mpr.QT), ("binary", mpr.BINARY)):
        binary = trait == "binary"
        cases = [(spec.case_class, draw(rng, spec)) for spec in specs(scale)]
        one = mpr.random_case(scale, 1)
        cases += [("below_min_cohorts", one(rng)), ("excluded_only", [])]
        n_excluded = 0
        for i, (case_class, inputs) in enumerate(cases):
            cohorts = sorted(rng.sample(range(len(COHORTS)), len(inputs)))
            rows = [
                pooled_row(rng, c, b, s, binary) for c, (b, s) in zip(cohorts, inputs)
            ]
            free = [c for c in range(len(COHORTS)) if c not in cohorts]
            n_extra = {"excluded_only": 2, "below_min_cohorts": 1}.get(
                case_class, int(free != [] and rng.random() < 0.4)
            )
            for c in rng.sample(free, n_extra):
                rows.append(excluded_row(rng, c, binary, n_excluded, scale))
                n_excluded += 1
            if binary and len(rows) > 1 and rng.random() < 0.3:
                j = rng.randrange(len(rows))
                # A finite headline with this kind stays poolable. A null
                # headline would be dropped as n_dropped_null_headline. The
                # stamp does not know which threshold produced the row.
                if rows[j].excluded is None and rows[j].p_value is not None:
                    rows[j] = replace(
                        rows[j],
                        regression_type="ScoreTest",
                        error_kind="spa_correction_failed",
                    )
            chrom = CHROMS[i % len(CHROMS)]
            index = i // len(CHROMS)
            position = 10_000 * (index + 1) + 7 * index
            a1, a2 = ALLELES[index % len(ALLELES)]
            variants.append(
                Variant(
                    variant_id=f"{chrom}:{position}:{a2}:{a1}",
                    chrom=chrom,
                    position=position,
                    a1=a1,
                    a2=a2,
                    phenotype=PHENOTYPES[trait],
                    trait=trait,
                    case_class=case_class,
                    rows=tuple(sorted(rows, key=lambda r: COHORTS.index(r.cohort))),
                )
            )
    return Fixture(cohorts=COHORTS, variants=tuple(variants))

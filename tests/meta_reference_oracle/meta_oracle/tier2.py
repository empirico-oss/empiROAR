"""Tier 2: the written meta rows against PLINK 1.9 ``--meta-analysis`` output.

Each cohort's pooled rows go to an ``.assoc`` file as exact decimals of the
same ``f32`` values, the case's cohorts in the case's order. Quantitative
traits run ``+ qt report-all``; binary traits put ``ln(OR)`` in the BETA
column and run ``+ logscale report-all``, which prints ``OR = exp(pooled)``.

Every printed field must equal the written value formatted as PLINK prints it
(``plink_meta``: ``%.4f`` effects under the half-even tie rule, ``%.4g`` P,
``%.4f`` Q, ``%.2f`` I). Two accepted divergences are counted, not hidden:

- ``p_floor_907``: PLINK prints a P below ``P_FLOOR`` (a subnormal, or ``0``
  from ``|z| ~ 37.65``); the written value must then be exactly ``P_FLOOR``.
- ``print_straddle``: the text differs, but is the print of a value inside the
  window the written value is gated to (the Tier 1 bound, plus 2 ``f32`` ULPs
  for the narrowed effect columns), so the two sides sit on opposite sides of
  a print boundary.

Rows PLINK pools from fewer cohorts than the case's ``--min-cohorts`` must be
absent from the written output; every other PLINK row must be present.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import plink_meta as pm

from meta_oracle import bounds as b
from meta_oracle.cases import MetaCase, MetaOutput
from meta_oracle.fixture import Fixture
from meta_oracle.tier1 import Expected, expected_rows

MODIFIERS = {"qt": ["qt", "report-all"], "binary": ["logscale", "report-all"]}
DIVERGENCES = ("tie", "print_straddle", "p_floor_907")


def f32_ulp(x: float) -> float:
    exponent = math.frexp(x)[1] if x else -125
    return math.ldexp(1.0, max(exponent, -125) - 24)


def fixed4(x: float) -> str:
    return format(x, ".4f")


def fixed2(x: float) -> str:
    return format(x, ".2f")


@dataclass
class FieldStats:
    rows: int = 0
    exact: int = 0
    divergences: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(DIVERGENCES, 0)
    )


@dataclass
class Tier2Result:
    case: MetaCase
    plink_rows: int = 0
    compared: int = 0
    absent_below_gate: int = 0
    fields: dict[str, FieldStats] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures

    def divergences(self) -> dict[str, int]:
        out = dict.fromkeys(DIVERGENCES, 0)
        for stats in self.fields.values():
            for name, n in stats.divergences.items():
                out[name] += n
        return out


def assoc_texts(fixture: Fixture, trait: str, cohorts: tuple[str, ...]) -> list[str]:
    lines: dict[str, list[str]] = {c: [] for c in cohorts}
    for v in fixture.variants:
        if v.trait != trait:
            continue
        for r in v.pooled(cohorts):
            assert r.beta is not None and r.se is not None
            row = pm.AssocRow(
                v.variant_id,
                int(v.chrom),
                v.position,
                pm.exact_decimal(r.beta),
                pm.exact_decimal(r.se),
                v.a1,
                v.a2,
                nmiss=r.n_samples,
            )
            lines[r.cohort].append(row.line(float(r.beta), float(r.se)))
    return [pm.assoc_text(pm.QT_HEADER, lines[c]) for c in cohorts]


class Comparator:
    def __init__(self, result: Tier2Result) -> None:
        self.result = result

    def field(
        self,
        label: str,
        name: str,
        printed: str,
        value: float,
        window: tuple[float, float],
        render: Callable[[float], str],
        tie_rule: bool = False,
    ) -> None:
        stats = self.result.fields.setdefault(name, FieldStats())
        stats.rows += 1
        if printed == render(value):
            stats.exact += 1
            return
        if tie_rule and pm.fixed4_tie(printed, value):
            stats.divergences["tie"] += 1
            return
        lo, hi = window
        if lo <= value <= hi and printed in {render(lo), render(hi)}:
            stats.divergences["print_straddle"] += 1
            return
        self.result.failures.append(
            f"{label} {name}: PLINK printed {printed}, written value {value!r} prints "
            f"{render(value)} (accepted window [{lo!r}, {hi!r}])"
        )

    def p_field(
        self, label: str, name: str, printed: str, value: float, bound: float | None
    ) -> None:
        stats = self.result.fields.setdefault(name, FieldStats())
        if float(printed) < b.P_FLOOR:
            stats.rows += 1
            if value == b.P_FLOOR:
                stats.divergences["p_floor_907"] += 1
            else:
                self.result.failures.append(
                    f"{label} {name}: PLINK printed {printed} (below P_FLOOR), "
                    f"written {value!r}, expected exactly {b.P_FLOOR!r}"
                )
            return
        width = 2 * bound if bound is not None else 0.0
        self.field(
            label, name, printed, value, (value - width, value + width), pm.format_p
        )


def effect_window(value: float, f64_bound: float) -> tuple[float, float]:
    width = 2 * f32_ulp(value) + f64_bound
    return value - width, value + width


def compare_row(
    cmp: Comparator,
    label: str,
    plink: dict[str, str],
    e: Expected,
    row: dict,
    case: MetaCase,
) -> None:
    bd = b.case_bounds(e.ref)
    binary = e.variant.trait == "binary"
    for name, want in (
        ("CHR", e.variant.chrom),
        ("BP", str(row["position"])),
        ("A1", e.variant.a1),
        ("A2", e.variant.a2),
        ("N", str(row["n_studies"])),
    ):
        stats = cmp.result.fields.setdefault(name, FieldStats())
        stats.rows += 1
        if plink[name] == want:
            stats.exact += 1
        else:
            cmp.result.failures.append(
                f"{label} {name}: PLINK {plink[name]}, expected {want}"
            )
    if case.random_effects:
        p_col, effect_col, p_bound, beta_bound = "P(R)", "BETA(R)", bd.re_p, bd.re_beta
    else:
        p_col, effect_col, p_bound, beta_bound = "P", "BETA", bd.fe_p, bd.fe_beta
    cmp.p_field(label, p_col, plink[p_col], row["meta_p_value"], p_bound)
    lo, hi = effect_window(row["meta_beta"], beta_bound)
    if binary:
        effect_col = effect_col.replace("BETA", "OR")
        cmp.field(
            label,
            effect_col,
            plink[effect_col],
            math.exp(row["meta_beta"]),
            (math.exp(lo), math.exp(hi)),
            fixed4,
            tie_rule=True,
        )
    else:
        cmp.field(
            label,
            effect_col,
            plink[effect_col],
            row["meta_beta"],
            (lo, hi),
            fixed4,
            tie_rule=True,
        )
    if e.ref.q_stat is None:
        for name in ("Q", "I"):
            if plink[name] != "NA":
                cmp.result.failures.append(
                    f"{label} {name}: PLINK {plink[name]} for one cohort"
                )
        return
    q_width = 2 * bd.q_p if bd.q_p is not None else 0.0
    q = row["meta_q"]
    cmp.field(label, "Q", plink["Q"], q, (q - q_width, q + q_width), fixed4)
    i2 = row["meta_i2"]
    cmp.field(label, "I", plink["I"], i2, (i2 - 2 * bd.i2, i2 + 2 * bd.i2), fixed2)


def compare(
    fixture: Fixture,
    case: MetaCase,
    output: MetaOutput,
    plink: str,
    workdir: Path,
) -> Tier2Result:
    result = Tier2Result(case)
    cohorts = case.resolved_cohorts(fixture.cohorts)
    expected = expected_rows(fixture, case)
    cmp = Comparator(result)
    for trait, modifiers in MODIFIERS.items():
        variants = {v.variant_id: v for v in fixture.variants if v.trait == trait}
        phenotype = next(iter(variants.values())).phenotype
        run = pm.run_meta(
            plink,
            assoc_texts(fixture, trait, cohorts),
            modifiers,
            workdir=workdir / f"plink_{case.name}_{trait}",
        )
        header = pm.META_HEADER_BINARY if trait == "binary" else pm.META_HEADER_QT
        if run.text.splitlines()[0] != header:
            result.failures.append(
                f"{trait}: unexpected plink.meta header {run.text.splitlines()[0]!r}"
            )
            continue
        pooled_somewhere = {vid for vid, v in variants.items() if v.pooled(cohorts)}
        for vid in sorted(pooled_somewhere - set(run.rows)):
            result.failures.append(
                f"{trait} {vid}: pooled by at least one cohort, absent from plink.meta"
            )
        written = {key[2] for key in output.rows if key[0] == phenotype}
        for vid in sorted(written - set(run.rows)):
            result.failures.append(
                f"{trait} {vid}: written by empiroar, absent from plink.meta"
            )
        for vid, fields in sorted(run.rows.items()):
            result.plink_rows += 1
            v = variants.get(vid)
            if v is None:
                result.failures.append(
                    f"{trait} {vid}: in plink.meta, not in the fixture"
                )
                continue
            n = int(fields["N"])
            if n != len(v.pooled(cohorts)):
                result.failures.append(
                    f"{trait} {vid}: PLINK N={n}, fixture pools {len(v.pooled(cohorts))}"
                )
            key = (phenotype, v.chrom, vid)
            label = f"{trait} {vid} ({v.case_class}, k={n})"
            if n < case.gate:
                if key in output.rows:
                    result.failures.append(
                        f"{label}: written although below --min-cohorts {case.gate}"
                    )
                else:
                    result.absent_below_gate += 1
                continue
            if key not in output.rows or key not in expected:
                result.failures.append(f"{label}: PLINK pools it, no row written")
                continue
            result.compared += 1
            compare_row(cmp, label, fields, expected[key], output.rows[key], case)
    return result

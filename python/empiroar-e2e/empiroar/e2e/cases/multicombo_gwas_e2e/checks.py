"""Checks for the multicombo -> GWAS (LOCO) case.

- ``MulticomboSummaryLine``: the run's one stderr summary line, verbatim, with
  ``{output}`` standing for the output path.
- ``MulticomboManifestStatus``: which combos the manifest skips and why, which
  read a swapped row, how many shadowed conditions each dropped, and the
  value counts of named combos.
- ``ComboGwasRows``: GWAS on the combos dataset emits exactly one row per
  written combo, keyed ``combo:{name}``, at the manifest's anchor (chromosome
  in the input's stored spelling, and position).
- ``SingleVariantComboParity``: a combo that copies one variant's ALT dosage
  reproduces that variant's GWAS beta, standard error and p-value exactly; a
  combo written in the swapped orientation reproduces them with beta negated.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from empiroar.e2e.cases.multicombo_gwas_e2e.invocation import multicombo_stderr_path
from empiroar.results import MulticomboResults
from empiroar.results.records.multicombo import MulticomboManifestRecord
from empiroar.testkit.core.checks.base import CheckContext, CheckModel, OutputReader
from empiroar.testkit.core.primitives import FrozenModel
from empiroar.testkit.core.value_objects import CheckResult, Metric

_SUMMARY_MARKER = "multicombo: wrote "


def _manifest(reader: OutputReader) -> list[MulticomboManifestRecord]:
    return list(MulticomboResults.from_path(reader.output_path).manifest_records())


def _gwas_rows(reader: OutputReader) -> list[Any]:
    return list(reader.results.to_records())  # type: ignore[attr-defined]


def _missing(key: str) -> CheckResult:
    return CheckResult.fail(details={"error": f"missing output key {key!r}"})


class MulticomboSummaryLine(CheckModel):
    output_key: str = "combos_dataset"
    expected: str
    level: str = "WARNING"
    name: str = "multicombo_summary_line"

    def applies_to(self, output_type: str) -> bool:
        return output_type == "roar_dataset"

    def evaluate(self, ctx: CheckContext) -> CheckResult:
        reader = ctx.outputs.get(self.output_key)
        if reader is None:
            return _missing(self.output_key)
        stderr = multicombo_stderr_path(reader.output_path).read_text(encoding="utf-8")
        lines = [line for line in stderr.splitlines() if _SUMMARY_MARKER in line]
        expected = self.expected.replace("{output}", reader.output_path)
        wanted = f"[{self.level}] {expected}"
        if len(lines) == 1 and lines[0].endswith(wanted):
            return CheckResult.success(consumed=(self.output_key,))
        return CheckResult.fail(
            consumed=(self.output_key,),
            details={"expected": wanted, "summary_lines": lines},
        )


class MulticomboManifestStatus(CheckModel):
    output_key: str = "combos_dataset"
    skipped: dict[str, str]
    swapped: list[str]
    dropped_conditions: dict[str, int]
    # (n_value_0, n_value_1, n_value_2, n_null) per combo name.
    value_counts: dict[str, tuple[int, int, int, int]] = {}
    name: str = "multicombo_manifest_status"

    def applies_to(self, output_type: str) -> bool:
        return output_type == "roar_dataset"

    def evaluate(self, ctx: CheckContext) -> CheckResult:
        reader = ctx.outputs.get(self.output_key)
        if reader is None:
            return _missing(self.output_key)
        records = _manifest(reader)
        observed = {
            "skipped": {r.name: r.skip_reason for r in records if r.status != "ok"},
            "swapped": sorted(
                r.name
                for r in records
                if any(t.term_match == "swapped" for t in r.terms)
            ),
            "dropped_conditions": {
                r.name: len(r.dropped_conditions)
                for r in records
                if r.dropped_conditions
            },
            "value_counts": {
                r.name: (r.n_value_0, r.n_value_1, r.n_value_2, r.n_null)
                for r in records
                if r.name in self.value_counts
            },
        }
        expected = {
            "skipped": self.skipped,
            "swapped": sorted(self.swapped),
            "dropped_conditions": self.dropped_conditions,
            "value_counts": self.value_counts,
        }
        metrics = (
            Metric(
                name="multicombo_written",
                value=float(sum(r.status == "ok" for r in records)),
                unit="combos",
                source=self.name,
                direction="higher_is_better",
            ),
        )
        if observed == expected:
            return CheckResult.success(metrics=metrics, consumed=(self.output_key,))
        return CheckResult.fail(
            metrics=metrics,
            consumed=(self.output_key,),
            details={"expected": expected, "observed": observed},
        )


class ComboGwasRows(CheckModel):
    output_key: str = "combo_gwas_results"
    combos_key: str = "combos_dataset"
    name: str = "combo_gwas_rows"

    def applies_to(self, output_type: str) -> bool:
        return output_type == "gwas_results"

    def evaluate(self, ctx: CheckContext) -> CheckResult:
        gwas = ctx.outputs.get(self.output_key)
        combos = ctx.outputs.get(self.combos_key)
        if gwas is None or combos is None:
            return _missing(self.output_key if gwas is None else self.combos_key)
        consumed = (self.output_key, self.combos_key)
        anchors = {
            r.entity_id: (r.partition or r.anchor_chrom, r.anchor_position)
            for r in _manifest(combos)
            if r.status == "ok"
        }
        rows = _gwas_rows(gwas)
        per_entity = Counter(row.genetic_entity_id for row in rows)
        misplaced = {
            row.genetic_entity_id: {
                "gwas": (row.chrom, row.position),
                "anchor": anchors.get(row.genetic_entity_id),
            }
            for row in rows
            if (row.chrom, row.position) != anchors.get(row.genetic_entity_id)
        }
        if set(per_entity) == set(anchors) and set(per_entity.values()) == {1}:
            if not misplaced:
                return CheckResult.success(consumed=consumed)
        return CheckResult.fail(
            consumed=consumed,
            details={
                "written": sorted(anchors),
                "gwas_rows": dict(per_entity),
                "misplaced": misplaced,
            },
        )


class ComboVariantPair(FrozenModel):
    combo: str
    variant: str
    swapped: bool = False


class SingleVariantComboParity(CheckModel):
    output_key: str = "combo_gwas_results"
    variant_key: str = "gwas_results"
    pairs: list[ComboVariantPair]
    # A swapped combo negates the genotype, so the test statistic is the same
    # number computed from opposite-signed sums; p may differ in the last bits.
    swapped_p_rtol: float = 1.0e-12
    name: str = "single_variant_combo_parity"

    def applies_to(self, output_type: str) -> bool:
        return output_type == "gwas_results"

    def evaluate(self, ctx: CheckContext) -> CheckResult:
        combos = ctx.outputs.get(self.output_key)
        variants = ctx.outputs.get(self.variant_key)
        if combos is None or variants is None:
            return _missing(self.output_key if combos is None else self.variant_key)
        consumed = (self.output_key, self.variant_key)
        rows = {
            row.genetic_entity_id: row
            for row in (*_gwas_rows(combos), *_gwas_rows(variants))
        }
        mismatches: dict[str, Any] = {}
        for pair in self.pairs:
            entity = f"combo:{pair.combo}"
            if entity not in rows or pair.variant not in rows:
                mismatches[pair.combo] = "no GWAS row"
                continue
            combo, variant = rows[entity], rows[pair.variant]
            sign = -1.0 if pair.swapped else 1.0
            p_matches = (
                abs(combo.p_value - variant.p_value)
                <= self.swapped_p_rtol * abs(variant.p_value)
                if pair.swapped
                else combo.p_value == variant.p_value
            )
            if (
                combo.beta != sign * variant.beta
                or combo.standard_error != variant.standard_error
                or not p_matches
            ):
                mismatches[pair.combo] = {
                    field: (getattr(combo, field), getattr(variant, field))
                    for field in ("beta", "standard_error", "p_value")
                }
        if not mismatches:
            return CheckResult.success(consumed=consumed)
        return CheckResult.fail(consumed=consumed, details={"mismatches": mismatches})

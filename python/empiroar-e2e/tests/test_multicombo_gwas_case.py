"""Unit tests for the multicombo -> GWAS case: its YAML wiring and its checks.

The checks read real files in the full case; here the GWAS readers are stand-ins
that expose only ``results.to_records()``, the surface the checks consult.
"""

from __future__ import annotations

import pathlib
import types
from typing import cast

from empiroar.e2e.cases.multicombo_gwas_e2e import checks
from empiroar.e2e.cases.multicombo_gwas_e2e.invocation import multicombo_stderr_path
from empiroar.testkit.core.checks.base import CheckContext, OutputReader
from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.value_objects import CodeVersion
from empiroar.testkit.plugins import resolve_plugins
from empiroar.testkit.settings import TestkitSettings

SUMMARY = (
    "multicombo: wrote 6 of 7 combos; skipped 1; remapped 1; dropped 1 conditions; "
    "1 combos >10% null; see {output}/_empiroar/multicombo_manifest.parquet"
)


def _ctx(**outputs: object) -> CheckContext:
    return CheckContext(
        outputs={key: cast(OutputReader, reader) for key, reader in outputs.items()},
        baseline=None,
        code_version=CodeVersion(
            tool_version="test", invocation_mechanism="pyo3", build_profile="debug"
        ),
        env_class=EnvironmentClass(),
    )


def _gwas(*rows: tuple[str, float, float, float]) -> object:
    records = [
        types.SimpleNamespace(
            genetic_entity_id=entity, beta=beta, standard_error=se, p_value=p
        )
        for entity, beta, se, p in rows
    ]
    return types.SimpleNamespace(
        output_path="/unused",
        metadata=None,
        results=types.SimpleNamespace(to_records=lambda: iter(records)),
    )


def test_the_bundle_loads_the_yaml_case_with_its_strategies_and_checks(
    tmp_path: pathlib.Path,
) -> None:
    settings = TestkitSettings.isolated(
        paths={"root": str(tmp_path)},
        providers={"definitions": ["empiroar.e2e.provider:e2e_provider"]},
    )
    (case,) = [
        c
        for c in resolve_plugins(settings).case_configs
        if c.name == "multicombo_gwas_e2e"
    ]
    assert [(t.tool, t.strategy) for t in case.tool_executions] == [
        ("wgr", "planted_cohort"),
        ("multicombo", "cli"),
        ("gwas", "planted_cohort"),
        ("gwas", "planted_cohort"),
    ]
    assert {c.check for c in case.checks} == {
        "MulticomboSummaryLine",
        "MulticomboManifestStatus",
        "ComboGwasRows",
        "SingleVariantComboParity",
    }


def test_summary_line_check_wants_one_line_at_the_stated_level(
    tmp_path: pathlib.Path,
) -> None:
    output = tmp_path / "combos.roar"
    stderr = multicombo_stderr_path(output)
    stderr.parent.mkdir(parents=True)
    stderr.write_text(
        "[2026-11-23 08:35:07][INFO] Variant planning stats\n"
        f"[2026-11-23 08:35:07][WARNING] {SUMMARY.replace('{output}', str(output))}\n",
        encoding="utf-8",
    )
    reader = types.SimpleNamespace(output_path=str(output), metadata=None)

    passing = checks.MulticomboSummaryLine(expected=SUMMARY)
    assert passing.evaluate(_ctx(combos_dataset=reader)).assessment == "success"
    wrong_level = checks.MulticomboSummaryLine(expected=SUMMARY, level="INFO")
    assert wrong_level.evaluate(_ctx(combos_dataset=reader)).assessment == "fail"


def test_parity_is_exact_and_a_swapped_combo_negates_beta_only() -> None:
    variants = _gwas(("chr1:1:A:C", 0.5, 0.1, 1e-3), ("chr2:2:G:T", -0.25, 0.2, 0.2))
    pairs = [
        checks.ComboVariantPair(combo="same", variant="chr1:1:A:C"),
        checks.ComboVariantPair(combo="flip", variant="chr2:2:G:T", swapped=True),
    ]
    check = checks.SingleVariantComboParity(pairs=pairs)

    matching = _gwas(("combo:same", 0.5, 0.1, 1e-3), ("combo:flip", 0.25, 0.2, 0.2))
    result = check.evaluate(_ctx(combo_gwas_results=matching, gwas_results=variants))
    assert result.assessment == "success", result.details

    off_by_an_ulp = _gwas(
        ("combo:same", 0.5, 0.1 + 2**-56, 1e-3), ("combo:flip", 0.25, 0.2, 0.2)
    )
    result = check.evaluate(
        _ctx(combo_gwas_results=off_by_an_ulp, gwas_results=variants)
    )
    assert result.assessment == "fail"
    assert set(result.details["mismatches"]) == {"same"}

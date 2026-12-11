#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Regenerate the imputed-BGEN dosage versus hard-call comparison.

Writes ``cohort.bgen`` from ``gwas_field_oracle.imputed_bgen``, imports it
twice with the same PLINK 2 command, once keeping dosages and once with
``erase-dosage``, and runs the same ``--glm`` on both imports. Writes
``expected_hard_call_glm.json`` (the hard-call run per site and phenotype,
with the phenotypes it used) and ``dosage_gap_by_maf.json`` (per MAF bin
summary of both runs).

A refresh fails when a run disagrees with the planted cohort: a dosage-run
``OBS_CT`` below N, an A1 other than ALT, a hard-call ``OBS_CT`` or
``A1_FREQ`` that does not match ``Variant.hard_calls()``, or any sample whose
call in the hard-call fileset's ``--export A`` differs from
``Variant.hard_calls()``. The published missing and miscall fractions use the
calls this check proves. Every output is built before any file is written.

A missing PLINK 2 is a non-zero exit unless ``--allow-missing-tools``, which
exits 0 and writes nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

from gwas_field_oracle.expected import _glm_effect, _number  # noqa: E402
from gwas_field_oracle.imputed_bgen import (  # noqa: E402
    ALT,
    CAUSAL_PER_BIN_PER_PHENOTYPE,
    HARD_CALL_MAX_DOSAGE_DISTANCE,
    MAF_BINS,
    N_SAMPLES,
    PHENOTYPES,
    PROBABILITY_BITS,
    SEED,
    SIGNIFICANCE_P,
    VARIANTS_PER_BIN,
    ImputedCohort,
    MafBin,
    Variant,
    bgen_bytes,
    causal_variance_explained,
    plant,
)
from gwas_field_oracle.plink import (  # noqa: E402
    PlinkUnavailable,
    _glm_table,
    _run,
    resolve_plink2,
)

FIXTURE = (
    ROOT / "crates" / "empiroar" / "tests" / "fixtures" / "imputed_hard_call_oracle"
)
BGEN = FIXTURE / "cohort.bgen"
EXPECTED = FIXTURE / "expected_hard_call_glm.json"
GAP = FIXTURE / "dosage_gap_by_maf.json"

DOSAGE_RUN = "dosage"
HARD_CALL_RUN = "hard_call"
PHENOTYPE_FILE = "pheno.txt"
GLM_COLUMNS = "chrom,pos,ref,alt,a1freq,nobs,beta,se,tz,p,err"
DECIMALS = 4
HARD_CALL_EXPORT = "hard_call_calls"
COUNTED_ALLELE_FILE = "counted_alt.txt"
BOOTSTRAP_SEED = SEED
BOOTSTRAP_RESAMPLES = 10_000

Rows = dict[str, dict[str, dict[str, str]]]
Calls = dict[str, tuple[int | None, ...]]


def import_command(
    plink2: str, bgen: str, out: str, *, erase_dosage: bool
) -> list[str]:
    make_pgen = ["--make-pgen", "erase-dosage"] if erase_dosage else ["--make-pgen"]
    return [
        plink2,
        "--bgen",
        bgen,
        "ref-first",
        "--const-fid",
        "0",
        "--hard-call-threshold",
        str(HARD_CALL_MAX_DOSAGE_DISTANCE),
        "--import-dosage-certainty",
        "0",
        "--threads",
        "1",
        *make_pgen,
        "--out",
        out,
    ]


def glm_command(plink2: str, pfile: str) -> list[str]:
    return [
        plink2,
        "--pfile",
        pfile,
        "--pheno",
        PHENOTYPE_FILE,
        "--pheno-name",
        *PHENOTYPES,
        "--glm",
        "omit-ref",
        "no-x-sex",
        "allow-no-covars",
        f"cols={GLM_COLUMNS}",
        "--threads",
        "1",
        "--out",
        pfile,
    ]


def export_command(plink2: str, pfile: str) -> list[str]:
    return [
        plink2,
        "--pfile",
        pfile,
        "--export",
        "A",
        "--export-allele",
        COUNTED_ALLELE_FILE,
        "--threads",
        "1",
        "--out",
        HARD_CALL_EXPORT,
    ]


def _commands(plink2: str, bgen: str) -> list[list[str]]:
    return [
        import_command(plink2, bgen, DOSAGE_RUN, erase_dosage=False),
        glm_command(plink2, DOSAGE_RUN),
        import_command(plink2, bgen, HARD_CALL_RUN, erase_dosage=True),
        glm_command(plink2, HARD_CALL_RUN),
        export_command(plink2, HARD_CALL_RUN),
    ]


def write_phenotype(path: Path, cohort: ImputedCohort) -> None:
    lines = ["FID IID " + " ".join(PHENOTYPES)]
    for index, sample_id in enumerate(cohort.sample_ids):
        values = " ".join(repr(cohort.phenotypes[name][index]) for name in PHENOTYPES)
        lines.append(f"0 {sample_id} {values}")
    path.write_text("\n".join(lines) + "\n")


def _read_run(work: Path, run: str) -> Rows:
    return {
        name: {row["ID"]: row for row in _glm_table(work, run, f"{name}.glm.linear")}
        for name in PHENOTYPES
    }


def write_counted_alleles(path: Path, cohort: ImputedCohort) -> None:
    path.write_text("".join(f"{v.bgen_id}\t{ALT}\n" for v in cohort.variants))


def _read_calls(work: Path, cohort: ImputedCohort) -> Calls:
    """Per variant, each sample's exported ALT count in BGEN sample order; NA is None."""
    with (work / f"{HARD_CALL_EXPORT}.raw").open() as handle:
        header = handle.readline().rstrip("\n").split("\t")
        rows = [line.rstrip("\n").split("\t") for line in handle]
    iid = header.index("IID")
    if tuple(row[iid] for row in rows) != cohort.sample_ids:
        raise RuntimeError("--export A sample order differs from the BGEN")
    calls = {}
    for variant in cohort.variants:
        column = header.index(f"{variant.bgen_id}_{ALT}")
        calls[variant.bgen_id] = tuple(
            None if row[column] == "NA" else int(row[column]) for row in rows
        )
    return calls


def run_plink(
    plink2: Path, cohort: ImputedCohort, bgen: bytes, work: Path
) -> tuple[Rows, Rows, Calls]:
    work.mkdir(parents=True, exist_ok=True)
    (work / BGEN.name).write_bytes(bgen)
    write_phenotype(work / PHENOTYPE_FILE, cohort)
    write_counted_alleles(work / COUNTED_ALLELE_FILE, cohort)
    for command in _commands(str(plink2), BGEN.name):
        _run(command, work)
    return (
        _read_run(work, DOSAGE_RUN),
        _read_run(work, HARD_CALL_RUN),
        _read_calls(work, cohort),
    )


def plink2_version(plink2: Path) -> str:
    completed = subprocess.run(
        [str(plink2), "--version"], check=True, text=True, capture_output=True
    )
    return completed.stdout.strip()


def check_runs(
    cohort: ImputedCohort, dosage: Rows, hard_call: Rows, calls: Calls
) -> None:
    for variant in cohort.variants:
        expected_calls = variant.hard_calls()
        if calls[variant.bgen_id] != expected_calls:
            mismatches = sum(
                a != b
                for a, b in zip(calls[variant.bgen_id], expected_calls, strict=True)
            )
            raise RuntimeError(
                f"{variant.bgen_id}: {mismatches} exported hard calls differ from the rule"
            )
        called = [call for call in expected_calls if call is not None]
        for name in PHENOTYPES:
            dosage_row = dosage[name].get(variant.bgen_id)
            hard_row = hard_call[name].get(variant.bgen_id)
            if dosage_row is None or hard_row is None:
                raise RuntimeError(f"{name} {variant.bgen_id}: missing from a run")
            if dosage_row["A1"] != ALT or hard_row["A1"] != ALT:
                raise RuntimeError(f"{name} {variant.bgen_id}: A1 is not {ALT}")
            if int(dosage_row["OBS_CT"]) != N_SAMPLES:
                raise RuntimeError(
                    f"{name} {variant.bgen_id}: dosage OBS_CT {dosage_row['OBS_CT']} != {N_SAMPLES}"
                )
            if int(hard_row["OBS_CT"]) != len(called):
                raise RuntimeError(
                    f"{name} {variant.bgen_id}: hard-call OBS_CT {hard_row['OBS_CT']} "
                    f"!= {len(called)} samples within {HARD_CALL_MAX_DOSAGE_DISTANCE} of a call"
                )
            alt_total = round(float(hard_row["A1_FREQ"]) * 2 * len(called))
            if alt_total != sum(called):
                raise RuntimeError(
                    f"{name} {variant.bgen_id}: hard-call A1_FREQ implies {alt_total} "
                    f"ALT copies, the calls hold {sum(called)}"
                )


def _plink_row(row: dict[str, str]) -> dict:
    return {
        "a1": row["A1"],
        "obs_ct": int(row["OBS_CT"]),
        "a1_freq": float(row["A1_FREQ"]),
        "quantitative_glm": _glm_effect(row),
        "p": _number(row["P"]),
        "err": row["ERRCODE"],
    }


def _provenance(plink2: Path, bgen_digest: str) -> dict:
    return {
        "source": "observed",
        "tool": plink2_version(plink2),
        "commands": [" ".join(command) for command in _commands("plink2", BGEN.name)],
        "bgen": BGEN.name,
        "bgen_sha256": bgen_digest,
        "seed": SEED,
        "n_samples": N_SAMPLES,
        "probability_bits": PROBABILITY_BITS,
        "hard_call_max_dosage_distance": HARD_CALL_MAX_DOSAGE_DISTANCE,
        "hard_call_check": (
            "every sample's call in the hard-call fileset's --export A equals the "
            "rule's call; per variant and phenotype the hard-call run's OBS_CT equals "
            "the called count and round(A1_FREQ * 2 * OBS_CT) equals the called ALT "
            "total"
        ),
    }


def expected_document(cohort: ImputedCohort, hard_call: Rows, provenance: dict) -> dict:
    sites = [
        {
            "variant_id": variant.variant_id,
            "bgen_id": variant.bgen_id,
            "position": variant.position,
            "maf": variant.maf,
            "maf_bin": variant.maf_bin.label,
            "causal_for": variant.causal_for,
            "true_beta": variant.true_beta,
            "plink": {
                name: _plink_row(hard_call[name][variant.bgen_id])
                for name in PHENOTYPES
            },
        }
        for variant in cohort.variants
    ]
    return {
        "contract": {
            **provenance,
            "tested_allele": "ALT",
            "rule": (
                "a sample's call is the integer nearest its expected ALT dosage when "
                "that distance is at most hard_call_max_dosage_distance; otherwise missing"
            ),
        },
        "phenotypes": {
            "sample_ids": list(cohort.sample_ids),
            "quantitative": {
                name: list(cohort.phenotypes[name]) for name in PHENOTYPES
            },
        },
        "sites": sites,
    }


@dataclass(frozen=True)
class SiteTest:
    variant: Variant
    phenotype: str
    dosage: dict[str, str]
    hard_call: dict[str, str]

    @property
    def causal(self) -> bool:
        return self.variant.causal_for == self.phenotype


def _significant(row: dict[str, str]) -> bool:
    p = _number(row["P"])
    return p is not None and p < SIGNIFICANCE_P


def _testable(row: dict[str, str]) -> bool:
    return _number(row["BETA"]) is not None


def _crossings(tests: list[SiteTest]) -> dict[str, int]:
    dosage = [_significant(test.dosage) for test in tests]
    hard_call = [_significant(test.hard_call) for test in tests]
    pairs = list(zip(dosage, hard_call, strict=True))
    return {
        "tests": len(tests),
        "significant_dosage": sum(dosage),
        "significant_hard_call": sum(hard_call),
        "dosage_only": sum(d and not h for d, h in pairs),
        "hard_call_only": sum(h and not d for d, h in pairs),
        "untestable_hard_call": sum(not _testable(test.hard_call) for test in tests),
    }


def _beta(row: dict[str, str]) -> float:
    return float(row["BETA"])


def _chi_square(row: dict[str, str]) -> float:
    t_stat = _number(row["T_STAT"])
    return 0.0 if t_stat is None else t_stat**2


def _causal(test: SiteTest) -> bool:
    return test.causal


def _causal_estimable(test: SiteTest) -> bool:
    return test.causal and _testable(test.hard_call)


@dataclass(frozen=True)
class Ratio:
    """A ratio of sums over the tests ``selects`` keeps."""

    name: str
    selects: Callable[[SiteTest], bool]
    numerator: Callable[[SiteTest], float]
    denominator: Callable[[SiteTest], float]

    def of(self, tests: list[SiteTest]) -> float:
        denominator = sum(map(self.denominator, tests))
        if denominator == 0.0:
            raise ValueError(f"{self.name}: denominator sums to 0")
        return sum(map(self.numerator, tests)) / denominator


# Every beta ratio sums over the same tests, so dividing the two over-true
# ratios gives exactly beta_hard_call_over_dosage, whose bootstrap is paired.
RATIOS = (
    Ratio(
        "beta_dosage_over_true",
        _causal_estimable,
        lambda t: _beta(t.dosage),
        lambda t: t.variant.true_beta,
    ),
    Ratio(
        "beta_hard_call_over_true",
        _causal_estimable,
        lambda t: _beta(t.hard_call),
        lambda t: t.variant.true_beta,
    ),
    Ratio(
        "beta_hard_call_over_dosage",
        _causal_estimable,
        lambda t: _beta(t.hard_call),
        lambda t: _beta(t.dosage),
    ),
    Ratio(
        "chi_square_hard_call_over_dosage",
        _causal,
        lambda t: _chi_square(t.hard_call),
        lambda t: _chi_square(t.dosage),
    ),
)


def _bootstrap_interval(
    ratio: Ratio, tests: list[SiteTest], rng: random.Random
) -> list[float]:
    n = len(tests)
    replicates = [
        ratio.of([tests[int(rng.random() * n)] for _ in range(n)])
        for _ in range(BOOTSTRAP_RESAMPLES)
    ]
    cuts = statistics.quantiles(replicates, n=40, method="inclusive")
    return [round(cuts[0], DECIMALS), round(cuts[-1], DECIMALS)]


def _estimate(scope: str, ratio: Ratio, tests: list[SiteTest]) -> dict:
    if not tests:
        raise ValueError(f"{scope}: {ratio.name} has no tests to sum over")
    rng = random.Random(f"{BOOTSTRAP_SEED}/{scope}/{ratio.name}")
    return {
        "estimate": round(ratio.of(tests), DECIMALS),
        "ci95": _bootstrap_interval(ratio, tests, rng),
        "tests": len(tests),
    }


def _causal_effects(scope: str, tests: list[SiteTest]) -> dict[str, dict]:
    return {
        ratio.name: _estimate(scope, ratio, [t for t in tests if ratio.selects(t)])
        for ratio in RATIOS
    }


def _squared_correlation(x: tuple[float, ...], y: tuple[int, ...]) -> float:
    n = len(x)
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    cov = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y, strict=True))
    var_x = sum((a - mean_x) ** 2 for a in x)
    var_y = sum((b - mean_y) ** 2 for b in y)
    return cov * cov / (var_x * var_y)


def _missingness(scope: str, variants: list[Variant]) -> dict[str, float]:
    missing = 0
    carriers = 0
    called_carriers = 0
    missing_carriers = 0
    miscalled_carriers = 0
    for variant in variants:
        for genotype, call in zip(variant.genotypes, variant.hard_calls(), strict=True):
            missing += call is None
            if genotype > 0:
                carriers += 1
                missing_carriers += call is None
                called_carriers += call is not None
                miscalled_carriers += call is not None and call != genotype
    if called_carriers == 0:
        raise ValueError(f"{scope}: no carrier has a hard call")
    return {
        "hard_call_missing_fraction": round(
            missing / (N_SAMPLES * len(variants)), DECIMALS
        ),
        "carrier_missing_fraction": round(missing_carriers / carriers, DECIMALS),
        "carrier_miscalled_fraction": round(miscalled_carriers / carriers, DECIMALS),
        "called_carrier_miscalled_fraction": round(
            miscalled_carriers / called_carriers, DECIMALS
        ),
    }


def _summary(scope: str, variants: list[Variant], tests: list[SiteTest]) -> dict:
    r2 = [_squared_correlation(v.dosages(), v.genotypes) for v in variants]
    return {
        "variants": len(variants),
        "dosage_r2": round(sum(r2) / len(r2), DECIMALS),
        **_missingness(scope, variants),
        "causal": _crossings([test for test in tests if test.causal]),
        "null": _crossings([test for test in tests if not test.causal]),
        "causal_effect": _causal_effects(scope, tests),
    }


def _bin_summary(
    maf_bin: MafBin, variants: list[Variant], tests: list[SiteTest]
) -> dict:
    return {
        "maf_bin": maf_bin.label,
        "maf_low": maf_bin.low,
        "maf_high": maf_bin.high,
        "sigma": maf_bin.sigma,
        **_summary(maf_bin.label, variants, tests),
    }


def gap_document(
    cohort: ImputedCohort, dosage: Rows, hard_call: Rows, provenance: dict
) -> dict:
    tests = [
        SiteTest(
            variant,
            name,
            dosage[name][variant.bgen_id],
            hard_call[name][variant.bgen_id],
        )
        for variant in cohort.variants
        for name in PHENOTYPES
    ]
    bins = []
    for maf_bin in MAF_BINS:
        variants = [v for v in cohort.variants if v.maf_bin == maf_bin]
        bins.append(
            _bin_summary(
                maf_bin, variants, [t for t in tests if t.variant.maf_bin == maf_bin]
            )
        )
    return {
        "contract": {
            **provenance,
            "variants_per_bin": VARIANTS_PER_BIN,
            "phenotypes": list(PHENOTYPES),
            "causal_per_bin_per_phenotype": CAUSAL_PER_BIN_PER_PHENOTYPE,
            "causal_variance_explained": round(causal_variance_explained(), 6),
            "causal_variance_explained_rule": (
                "c / (n_samples + c), c the 1-df chi-square at significance_p: "
                "power one half with perfect genotypes"
            ),
            "significance_p": SIGNIFICANCE_P,
            "model": (
                "planted ALT count g observed as y = g + sigma * z; stored probabilities "
                "are P(g | y) under the variant's Hardy-Weinberg prior"
            ),
            "dosage_r2": "mean over variants of squared correlation of stored dosage with g",
            "carrier_missing_fraction": "missing hard calls among samples with g > 0",
            "carrier_miscalled_fraction": (
                "hard calls present but not equal to g, among all samples with g > 0"
            ),
            "called_carrier_miscalled_fraction": (
                "hard calls present but not equal to g, among samples with g > 0 "
                "that have a hard call"
            ),
            "causal_effect": (
                "ratios of sums over causal tests; the three beta ratios sum over the "
                "same tests, those the hard-call run could estimate, so "
                "beta_hard_call_over_dosage is the paired comparison of the two "
                "over-true ratios; the chi-square ratio sums over every causal test and "
                "counts an untestable one as 0; tests is the number each ratio sums over"
            ),
            "ci95": (
                "percentile interval (2.5%, 97.5%) of the ratio over bootstrap_resamples "
                "resamples, with replacement, of the tests it sums over; stdlib random "
                "seeded with '<bootstrap_seed>/<maf_bin or all>/<ratio name>'"
            ),
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        },
        "bins": bins,
        "all": _summary("all", list(cohort.variants), tests),
    }


def _serialize(document: dict) -> str:
    return json.dumps(document, indent=2) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-missing-tools",
        action="store_true",
        help="exit 0 when PLINK 2 cannot be resolved; write nothing",
    )
    parser.add_argument(
        "--work",
        type=Path,
        default=None,
        help="directory for the PLINK 2 runs (default: a removed temp dir)",
    )
    args = parser.parse_args()

    try:
        plink2 = resolve_plink2()
    except PlinkUnavailable as exc:
        if args.allow_missing_tools:
            print(
                f"PLINK 2 unavailable ({exc}); leaving {FIXTURE} unchanged",
                file=sys.stderr,
            )
            return 0
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    cohort = plant()
    payload = bgen_bytes(cohort)
    with tempfile.TemporaryDirectory() as scratch:
        work = args.work or Path(scratch)
        dosage, hard_call, calls = run_plink(plink2, cohort, payload, work)
    check_runs(cohort, dosage, hard_call, calls)
    provenance = _provenance(plink2, hashlib.sha256(payload).hexdigest())
    expected = _serialize(expected_document(cohort, hard_call, provenance))
    gap = _serialize(gap_document(cohort, dosage, hard_call, provenance))
    FIXTURE.mkdir(parents=True, exist_ok=True)
    BGEN.write_bytes(payload)
    EXPECTED.write_text(expected)
    GAP.write_text(gap)
    print(
        f"wrote {BGEN} ({len(payload)} bytes), {EXPECTED.name}, {GAP.name} with {plink2}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

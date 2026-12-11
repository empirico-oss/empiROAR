#!/usr/bin/env python3
"""Refresh the missingness REGENIE snapshot.

Writes a second snapshot under ``fixtures/missingness/``. It does not read or
write ``fixtures/cohort.roar``, ``fixtures/planted_cohort.json``,
``fixtures/expected_qt_effects.json``, or ``fixtures/expected_loco.json``.

The cohort is the checked-in 25,000-sample tree with a planted missingness
mask (``missingness_plant``) and four phenotypes, two quantitative and two
binary, each with its own missing mask. REGENIE v4.1 then runs:

- step 1, quantitative and binary, on each trait (the LOCO offsets)
- step 2 quantitative with ``--pred`` on both quantitative traits
- step 2 binary ``--firth --approx`` and ``--spa`` on both binary traits

The refresh confirms REGENIE's handling from the files it writes. It does
not assume it. A missing call that changes ``N`` is drop-missing. A missing
call that leaves ``N`` at the called-phenotype count is mean-imputation.
Empiroar's written ``n_samples`` is the called count on both, so N agrees
and the recorded difference is the effect estimate. A row whose handling
disagrees is recorded in ``design_differences`` with the reason and is not
given a looser tolerance.

A missing tree, a missing simulation extension, a missing REGENIE v4.1
binary, or a REGENIE refusal is a non-zero exit. There is no
``--allow-missing-tools``.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import json
import math
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# A built extension may live in another checkout of the same commit. It has to
# precede the worktree package, which has no compiled module and would shadow it.
_SIMULATION = (
    Path(os.environ["EMPIROAR_SIMULATION"])
    if os.environ.get("EMPIROAR_SIMULATION")
    else ROOT / "python" / "empiroar-simulation"
)
if _SIMULATION.is_dir():
    sys.path.insert(0, str(_SIMULATION))
sys.path.insert(0, str(HERE))

from constants import BLOCK_SIZE, PLANTED_BETA  # noqa: E402
from genotype_source import GenotypeSourceFailed, load  # noqa: E402
from missingness_plant import (  # noqa: E402
    MISSINGNESS_N_SAMPLES,  # noqa: E402
    BINARY_TRAITS,
    QUANTITATIVE_TRAITS,
    TRAIT_NAMES,
    MissingnessPlantError,
    apply_binary_mask,
    apply_quantitative_mask,
    plant_genotype_missingness,
    plant_phenotype_masks,
)
from plant import plant  # noqa: E402
from project_plink import write_bed, write_bim, write_fam  # noqa: E402
from refresh_expected import (  # noqa: E402
    RefreshFailed,
    _parse_loco,
    _read_table,
    _resolve_regenie,
    _run,
    _tool_version,
)
from roar_missingness import (  # noqa: E402
    RoarMissingnessError,
    install_published_dataset,
    publish_retained_missingness,
)

FIXTURES = HERE / "fixtures" / "missingness"
EFFECT_REL = 1e-3
EFFECT_ABS = 1e-6
LOCO_A = 1e-4
LOCO_B = 0.001
LOCO_RESIDUAL = 0.01


def _na(value: float | int | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "NA"
    if isinstance(value, float):
        return f"{value:.8g}"
    return str(value)


def _write_phenotype(path: Path, cohort, masks) -> None:
    header = " ".join(("FID", "IID", *TRAIT_NAMES))
    lines = [header]
    for index, sample_id in enumerate(cohort.sample_ids):
        cells = [
            _na(masks.quantitative[trait][index]) for trait in QUANTITATIVE_TRAITS
        ] + [_na(masks.binary[trait][index]) for trait in BINARY_TRAITS]
        lines.append(f"0 {sample_id} {' '.join(cells)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_inputs(work: Path, cohort, masks) -> dict[str, Path]:
    directory = work / "inputs"
    directory.mkdir(parents=True, exist_ok=True)
    bed = directory / "cohort.bed"
    write_bed(bed, cohort)
    write_bim(directory / "cohort.bim", cohort)
    write_fam(directory / "cohort.fam", cohort)
    pheno = directory / "phenotype.txt"
    covar = directory / "covariates.txt"
    keep = directory / "keep_samples.txt"
    _write_phenotype(pheno, cohort, masks)
    covar_lines = [f"FID IID {cohort.covariate_name}"]
    covar_lines.extend(
        f"0 {sample_id} {value:.8g}"
        for sample_id, value in zip(cohort.sample_ids, cohort.covariate, strict=True)
    )
    covar.write_text("\n".join(covar_lines) + "\n", encoding="utf-8")
    keep.write_text(
        "\n".join(f"0 {sample_id}" for sample_id in cohort.sample_ids) + "\n",
        encoding="utf-8",
    )
    return {"bed": bed, "pheno": pheno, "covar": covar, "keep": keep}


def _write_step1_bed(work: Path, cohort, excluded: set[str]) -> Path:
    """BED for step 1, without the sites whose called dosages have zero variance.

    Step 2 reads the full BED. REGENIE step 1 aborts on a zero-variance site,
    so those sites are absent here and present in the step-2 comparison.
    """
    directory = work / "step1_bed"
    directory.mkdir(parents=True, exist_ok=True)
    keep = [
        index
        for index in range(cohort.genotypes.n_sites)
        if cohort.genotypes.variant_id(index) not in excluded
    ]
    from plant import GenotypeMatrix

    kept = GenotypeMatrix(
        sample_ids=cohort.genotypes.sample_ids,
        chroms=tuple(cohort.genotypes.chroms[index] for index in keep),
        positions=tuple(cohort.genotypes.positions[index] for index in keep),
        refs=tuple(cohort.genotypes.refs[index] for index in keep),
        alts=tuple(cohort.genotypes.alts[index] for index in keep),
        dosages=tuple(cohort.genotypes.dosages[index] for index in keep),
        roles=tuple(cohort.genotypes.roles[index] for index in keep),
        reference_swapped=tuple(
            cohort.genotypes.reference_swapped[index] for index in keep
        ),
        causal_index=0,
    )
    bed = directory / "cohort.bed"
    write_bed(
        bed, type("Cohort", (), {"n_samples": kept.n_samples, "genotypes": kept})()
    )
    write_bim(directory / "cohort.bim", type("Cohort", (), {"genotypes": kept})())
    shutil.copy(inputs_fam(work), directory / "cohort.fam")
    return bed


def inputs_fam(work: Path) -> Path:
    return work / "inputs" / "cohort.fam"


def _step1(
    binary: Path,
    work: Path,
    *,
    trait: str,
    kind: str,
    inputs: dict[str, Path],
    bed: Path,
) -> Path:
    out = work / "regenie" / trait / "step1"
    out.mkdir(parents=True, exist_ok=True)
    prefix = out / f"{trait}_step1"
    argv = [
        str(binary),
        "--step",
        "1",
        "--bed",
        str(bed.with_suffix("")),
        "--phenoFile",
        str(inputs["pheno"]),
        "--covarFile",
        str(inputs["covar"]),
        "--phenoCol",
        trait,
        "--covarCol",
        "cov",
        "--keep",
        str(inputs["keep"]),
        f"--{kind}",
        "--bsize",
        str(BLOCK_SIZE),
        "--threads",
        "1",
        "--lowmem",
        "--out",
        str(prefix),
    ]
    log = _run(argv, out / "step1.log")
    if "using LOOCV" in log:
        raise RefreshFailed(
            f"REGENIE {trait} step 1 used leave-one-out. The WGR comparison is "
            "REGENIE's default 5-fold, which applies above 5,000 analyzed samples."
        )
    if trait in ("qt1", "bt1") and "# CV folds       : [5]" not in log:
        raise RefreshFailed(
            f"REGENIE {trait} step 1 did not record 5 CV folds. The WGR "
            "comparison requires the default above 5,000 analyzed samples."
        )
    loco = Path(f"{prefix}_1.loco")
    pred = Path(f"{prefix}_pred.list")
    if not loco.is_file() or not pred.is_file():
        raise RefreshFailed(
            f"REGENIE {trait} step 1 did not write its loco and pred list"
        )
    return pred


def _step2(
    binary: Path,
    work: Path,
    *,
    trait: str,
    kind: str,
    inputs: dict[str, Path],
    pred: Path,
    extra: list[str],
) -> Path:
    out = work / "regenie" / trait / "step2" / "-".join(extra)
    out.mkdir(parents=True, exist_ok=True)
    prefix = out / f"{trait}_step2"
    argv = [
        str(binary),
        "--step",
        "2",
        "--bed",
        str(inputs["bed"].with_suffix("")),
        "--phenoFile",
        str(inputs["pheno"]),
        "--covarFile",
        str(inputs["covar"]),
        "--phenoCol",
        trait,
        "--covarCol",
        "cov",
        "--keep",
        str(inputs["keep"]),
        "--pred",
        str(pred),
        f"--{kind}",
        "--bsize",
        str(BLOCK_SIZE),
        "--minMAC",
        "0.5",
        "--threads",
        "1",
        "--out",
        str(prefix),
        *extra,
    ]
    _run(argv, out / "step2.log")
    written = Path(f"{prefix}_{trait}.regenie")
    if not written.is_file():
        raise RefreshFailed(f"REGENIE {trait} step 2 did not write {written.name}")
    return written


def _confirm_handling(
    rows: list[dict[str, str]], cohort, trait: str, pheno_missing: frozenset[int]
) -> dict[str, object]:
    """Read REGENIE's N against the called-phenotype count.

    Mean-imputation keeps REGENIE's N at the number of samples with a
    phenotype. Drop-missing lowers it by the missing calls among those
    samples. Empiroar's written n_samples is that called count either way.
    """
    called_phenotype = cohort.n_samples - len(pheno_missing)
    by_position = {
        cohort.genotypes.positions[i]: i for i in range(cohort.genotypes.n_sites)
    }
    observed: dict[str, str] = {}
    for row in rows:
        index = by_position.get(int(row["GENPOS"]))
        if index is None:
            raise RefreshFailed(
                f"REGENIE GENPOS {row['GENPOS']} is not in the planted matrix"
            )
        variant_id = cohort.genotypes.variant_id(index)
        reported = int(float(row["N"]))
        genotype_missing = {
            sample
            for sample, dosage in enumerate(cohort.genotypes.dosages[index])
            if dosage is None and sample not in pheno_missing
        }
        if reported == called_phenotype:
            handling = "mean_impute"
        elif reported == called_phenotype - len(genotype_missing):
            handling = "drop_missing"
        else:
            handling = f"other:N={reported}"
        observed[variant_id] = handling
    kinds = sorted(set(observed.values()))
    return {
        "trait": trait,
        "called_phenotype_n": called_phenotype,
        "handling_values": kinds,
        "per_variant": observed,
    }


def _effect_row(
    row: dict[str, str], cohort, trait: str, handling: str
) -> dict[str, object]:
    position = int(row["GENPOS"])
    index = {cohort.genotypes.positions[i]: i for i in range(cohort.genotypes.n_sites)}[
        position
    ]
    alt = cohort.genotypes.alts[index]
    ref = cohort.genotypes.refs[index]
    if {row["ALLELE0"], row["ALLELE1"]} != {ref, alt}:
        raise RefreshFailed(f"{trait} {position}: REGENIE alleles are not {ref}/{alt}")
    sign = 1.0 if row["ALLELE1"] == alt else -1.0
    beta_text, se_text, log10p_text = row["BETA"], row["SE"], row["LOG10P"]
    scored = beta_text != "NA" and se_text != "NA" and log10p_text != "NA"
    beta = sign * float(beta_text) if scored else None
    se = float(se_text) if scored else None
    log10p = float(log10p_text) if scored else None
    if scored and (not math.isfinite(beta) or not math.isfinite(se) or se <= 0.0):
        raise RefreshFailed(
            f"{trait} {position}: beta {beta} se {se} is not a finite effect"
        )
    return {
        "phenotype_id": trait,
        "variant_id": cohort.genotypes.variant_id(index),
        "chrom": cohort.genotypes.chroms[index],
        "position": position,
        "ref": ref,
        "alt": alt,
        "role": cohort.genotypes.roles[index],
        "allele_sign_to_alt": sign,
        "beta": beta,
        "se": se,
        "log10p": log10p,
        "regenie_scored": scored,
        "n": int(float(row["N"])),
        "genotype_handling": handling,
        "causal": cohort.genotypes.roles[index] == "causal",
    }


def _write(path: Path, document: dict[str, object]) -> None:
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _planted_document(
    cohort, masks, genotype_manifest: dict[str, object], dosage_sha: str
) -> dict[str, object]:
    def column(trait: str) -> list[float | None]:
        if trait in QUANTITATIVE_TRAITS:
            return [
                None if math.isnan(value) else value
                for value in masks.quantitative[trait]
            ]
        return [
            None if value is None else float(value) for value in masks.binary[trait]
        ]

    sites = genotype_manifest["sites"]
    published = [
        {key: value for key, value in site.items() if key != "missing_samples"}
        for site in sites
    ]
    causal_site = next(site for site in sites if site["role"] == "causal")
    return {
        "dosage_sha256": dosage_sha,
        "sample_ids": list(cohort.sample_ids),
        "covariate": list(cohort.covariate),
        "traits": list(TRAIT_NAMES),
        "quantitative_traits": list(QUANTITATIVE_TRAITS),
        "binary_traits": list(BINARY_TRAITS),
        "phenotypes": {trait: column(trait) for trait in TRAIT_NAMES},
        "phenotype_missing_counts": {
            trait: sum(value is None for value in column(trait))
            for trait in TRAIT_NAMES
        },
        "phenotype_masks": {
            "rates": masks.masks.rates,
            "correlated_trait": masks.masks.correlated_trait,
            "correlated_with": masks.masks.correlated_with,
            "correlated_overlap": len(
                masks.masks.missing[masks.masks.correlated_trait]
                & set(causal_site["missing_samples"])
            ),
        },
        "genotype_missingness": {
            **{
                key: value for key, value in genotype_manifest.items() if key != "sites"
            },
            "sites": published,
        },
        "n_samples": cohort.n_samples,
        "block_size": BLOCK_SIZE,
        "planted_beta": PLANTED_BETA,
    }


class _Masks:
    def __init__(self, quantitative, binary, masks):
        self.quantitative = quantitative
        self.binary = binary
        self.masks = masks


def refresh(work: Path, trees: Path) -> None:
    regenie = _resolve_regenie()
    version = _tool_version(regenie)
    if "v4.1" not in version:
        raise RefreshFailed(f"REGENIE version {version!r} is not v4.1")
    try:
        genotypes = load(trees, work / "source", expected_samples=MISSINGNESS_N_SAMPLES)
    except GenotypeSourceFailed as exc:
        raise RefreshFailed(str(exc)) from exc
    # Plant on the unmasked dosages. The one-site mask in the source matrix is
    # the existing cohort's contract; this snapshot draws its own.
    unmasked = genotypes.matrix
    base = plant(unmasked, noise_scale=0.25)
    try:
        masked, genotype_manifest = plant_genotype_missingness(
            unmasked, case_labels=base.binary
        )
    except MissingnessPlantError as exc:
        raise RefreshFailed(str(exc)) from exc
    cohort = plant(masked, noise_scale=0.25)
    causal_missing = {
        sample
        for sample, dosage in enumerate(cohort.genotypes.causal_dosages())
        if dosage is None
    }
    phenotype_masks = plant_phenotype_masks(
        cohort.n_samples,
        causal_missing=causal_missing,
        causal_variant_id=cohort.genotypes.variant_id(cohort.genotypes.causal_index),
    )
    masks = _Masks(
        quantitative={
            trait: apply_quantitative_mask(
                cohort.quantitative, phenotype_masks.missing[trait]
            )
            for trait in QUANTITATIVE_TRAITS
        },
        binary={
            trait: apply_binary_mask(cohort.binary, phenotype_masks.missing[trait])
            for trait in BINARY_TRAITS
        },
        masks=phenotype_masks,
    )
    inputs = _write_inputs(work, cohort, masks)
    if cohort.n_samples != MISSINGNESS_N_SAMPLES:
        raise RefreshFailed(
            f"planted cohort has {cohort.n_samples} samples, expected {MISSINGNESS_N_SAMPLES}"
        )
    short_called = [
        site["variant_id"]
        for site in genotype_manifest["sites"]
        if cohort.n_samples - site["n_missing"] <= 5000
    ]
    if short_called:
        raise RefreshFailed(
            "masked sites have 5,000 or fewer called genotypes: "
            + ", ".join(short_called)
        )
    dosage_sha = cohort.dosage_sha256()
    step1_bed = _write_step1_bed(
        work, cohort, set(genotype_manifest["step1_excluded_zero_variance"])
    )

    # REGENIE step 2 ignores a phenotype that has no step-1 file ("No step 1
    # file provided for phenotype so it will be ignored"). Each trait therefore
    # gets its own step 1. qt1 and bt1 are the LOCO comparison; qt2 and bt2
    # exist so a width-2 slice is a real slice.
    predictions = {
        trait: _step1(
            regenie,
            work,
            trait=trait,
            kind="qt" if trait in QUANTITATIVE_TRAITS else "bt",
            inputs=inputs,
            bed=step1_bed,
        )
        for trait in TRAIT_NAMES
    }

    handling_notes = []
    effects: dict[str, list[dict[str, object]]] = {}
    runs = {
        "qt": (["qt1", "qt2"], "qt", []),
        "firth": (
            list(BINARY_TRAITS),
            "bt",
            ["--firth", "--approx", "--pThresh", "0.05"],
        ),
        "spa": (list(BINARY_TRAITS), "bt", ["--spa", "--pThresh", "0.05"]),
    }
    by_position = {
        cohort.genotypes.positions[i]: i for i in range(cohort.genotypes.n_sites)
    }
    for label, (traits, kind, extra) in runs.items():
        for trait in traits:
            written = _step2(
                regenie,
                work,
                trait=trait,
                kind=kind,
                inputs=inputs,
                pred=predictions[trait],
                extra=extra,
            )
            _header, rows = _read_table(written)
            note = _confirm_handling(
                rows, cohort, trait, phenotype_masks.missing[trait]
            )
            note["run"] = label
            handling_notes.append(
                {key: value for key, value in note.items() if key != "per_variant"}
            )
            effects[f"{label}:{trait}"] = [
                _effect_row(
                    row,
                    cohort,
                    trait,
                    note["per_variant"][
                        cohort.genotypes.variant_id(by_position[int(row["GENPOS"])])
                    ],
                )
                for row in rows
            ]

    # N cannot distinguish a dropped call from mean imputation. REGENIE's FAQ
    # says missing genotypes are imputed to the per-SNP average, and N, AAF,
    # and INFO are computed from non-missing genotypes. Empiroar does the
    # same. The step-2 log only says it drops a missing phenotype. After the
    # bitmaps are disjoint, the remaining gaps are which number each program
    # writes, not the missing-genotype fit.
    design = [
        {
            "scope": "quantitative standard error",
            "reason": (
                "Empiroar writes the full-model OLS standard error from "
                "qt_estimate. REGENIE step 2 writes the null score standard "
                "error. The betas match. On a null site the two formulas are "
                "the same number. On the causal site the SNP explains most of "
                "the residual variance, so the full-model SE is about half "
                "the score SE (qt1 0.002661 vs 0.005779). Called-only SE and "
                "a residual-degrees-of-freedom rescaling match neither. The "
                "gate stays on the unmasked score beta and SE. The formulas "
                "are not changed to make the causal SE match."
            ),
            "observed_from": "disjoint-bitmap rescan and the numpy OLS "
            "reconstruction of chr1:23692:T:C",
        },
        {
            "scope": "Firth standard error",
            "reason": (
                "Empiroar stores the likelihood-ratio standard error, "
                "|beta| / sqrt(chi-square), from firth_lrt_standard_error. "
                "REGENIE --firth --approx without --firth-se stores the "
                "curvature standard error. Comparing LRT to LRT puts the SE "
                "gap at relative 0.0009. The beta gap remains 0.0014. A numpy "
                "Firth fit reproduces empiroar's beta, so this is the "
                "approximate-Firth residual, not a column mixup. The 0.001 "
                "gate is not loosened."
            ),
            "observed_from": "disjoint-bitmap Firth rows and the numpy Firth "
            "reconstruction",
        },
        {
            "scope": "SPA tail underflow",
            "reason": (
                "On the causal site the score is finite and matches REGENIE's "
                "score SE (0.024937). The saddlepoint root converges on both "
                "tails. The dominant tail's normal argument r is about -56.07 "
                "on bt1 and -55.47 on bt2 (the other tail is about -66.51 and "
                "-65.52), so Phi(r) is below the f64 range. "
                "finish_spa_from_interior works the tail in log space, so the "
                "row is SPA with p_value floored at 1e-308 and "
                "neg_log10_p_value from the log-space chi-square. REGENIE's "
                "adjusted chi-square is 1404, so the saddlepoint statistic "
                "does not match."
            ),
            "observed_from": "the Rust oracle's SPA run: chr1:23692:T:C is "
            "SPA with p_value 1e-308 and neg_log10_p_value 684.74 on bt1, "
            "670.18 on bt2",
        },
    ]

    kept = tuple(dict.fromkeys(cohort.genotypes.chroms))
    loco_rows = []
    loco_omitted: dict[str, int] = {}
    for trait in TRAIT_NAMES:
        analyzed = tuple(
            sample_id
            for index, sample_id in enumerate(cohort.sample_ids)
            if index not in phenotype_masks.missing[trait]
        )
        loco_path = predictions[trait].with_name(f"{trait}_step1_1.loco")
        rows, _note = _parse_loco(loco_path, analyzed, kept)
        for row in rows:
            row["phenotype_id"] = trait
        loco_rows.extend(rows)
        loco_omitted[trait] = cohort.n_samples - len(analyzed)

    payload = "\n".join(
        f"{cohort.genotypes.variant_id(index)}\t"
        + ",".join(
            "." if dosage is None else str(dosage)
            for dosage in cohort.genotypes.dosages[index]
        )
        for index in range(cohort.genotypes.n_sites)
    ).encode("utf-8")
    if hashlib.sha256(payload).hexdigest() != dosage_sha:
        raise RefreshFailed("dosage hash recomputation disagreed with the planter")

    retained = {
        cohort.genotypes.variant_id(index): {
            sample
            for sample, dosage in enumerate(cohort.genotypes.dosages[index])
            if dosage is None
        }
        for index in range(cohort.genotypes.n_sites)
        if any(dosage is None for dosage in cohort.genotypes.dosages[index])
    }
    roar = work / "source" / "cohort.roar"
    try:
        publish_retained_missingness(roar, retained, dosage_sha, cohort.n_samples)
        staged = work / "published" / "cohort.roar"
        if staged.exists():
            shutil.rmtree(staged)
        shutil.copytree(roar, staged)
        install_published_dataset(staged, FIXTURES / "cohort.roar")
    except RoarMissingnessError as exc:
        raise RefreshFailed(str(exc)) from exc

    FIXTURES.mkdir(parents=True, exist_ok=True)
    _write(
        FIXTURES / "planted_cohort.json",
        _planted_document(cohort, masks, genotype_manifest, dosage_sha),
    )
    _write(
        FIXTURES / "expected_effects.json",
        {
            "tool": "regenie",
            "tool_version": version,
            "dosage_sha256": dosage_sha,
            "tolerance": {"rel": EFFECT_REL, "abs_floor": EFFECT_ABS},
            "runs": effects,
            "design_differences": design,
            "n_samples": cohort.n_samples,
            "block_size": BLOCK_SIZE,
            "prediction_reuse": {
                "note": (
                    "Each trait has its own step-1 file. REGENIE step 2 ignores "
                    "a phenotype with no step-1 file, so qt2 and bt2 are not "
                    "residualized on qt1 and bt1."
                )
            },
        },
    )
    _write(
        FIXTURES / "expected_loco.json",
        {
            "tool": "regenie",
            "tool_version": version,
            "dosage_sha256": dosage_sha,
            "rows": loco_rows,
            "tolerance": {
                "affine_a_abs": LOCO_A,
                "affine_b_abs": LOCO_B,
                "max_residual": LOCO_RESIDUAL,
            },
            "n_samples": cohort.n_samples,
            "chromosomes": list(kept),
            "block_size": BLOCK_SIZE,
            "traits": list(TRAIT_NAMES),
            "omitted_missing_phenotype": loco_omitted,
            "omission_reason": (
                "REGENIE step 1 drops a sample whose phenotype is missing and "
                "writes no offset for it. The row count is analyzed N, not the "
                "cohort N. Empiroar's exporter skips a non-finite offset for "
                "the same reason, so the omitted sample has no row."
            ),
            "binary_offset_scale": (
                "qt1 and bt1 both use the same affine gate: |a| <= 1e-4, "
                "|b - 1| <= 0.001, residual <= 0.01. The two samples whose "
                "binary offsets pin a logistic null stay in this comparison. "
                "GWAS excludes them. WGR does not."
            ),
            "step1_cv": (
                "The WGR comparison is REGENIE's default above 5,000 analyzed "
                "samples, which is 5-fold CV. qt1 and bt1 are planted above "
                "that line, and the refresh refuses a step-1 log that says "
                "LOOCV or that does not record '# CV folds : [5]' for those "
                "traits. At or below 5,000 a binary step 1 forces leave-one-out "
                "and ignores --cv. Empiroar stays on 5-fold either way, so that "
                "offset is a different procedure. qt2 may sit below the line; "
                "it is not a WGR comparison."
            ),
        },
    )
    _write(
        FIXTURES / "manifest.json",
        {
            "tool_version": version,
            "dosage_sha256": dosage_sha,
            "genotype_missingness": {
                key: value for key, value in genotype_manifest.items() if key != "sites"
            },
            "sites": [
                {key: value for key, value in site.items() if key != "missing_samples"}
                for site in genotype_manifest["sites"]
            ],
            "phenotype_missing_counts": {
                trait: len(phenotype_masks.missing[trait]) for trait in TRAIT_NAMES
            },
            "handling": handling_notes,
            "design_differences": design,
            "n_samples": MISSINGNESS_N_SAMPLES,
        },
    )
    print(
        f"wrote missingness snapshot sites={cohort.genotypes.n_sites} "
        f"masked={genotype_manifest['n_sites_with_missing']} "
        f"design_differences={len(design)}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument(
        "--trees",
        type=Path,
        default=HERE / "fixtures" / "missingness" / "cohort.trees",
    )
    args = parser.parse_args(argv)
    try:
        refresh(args.work, args.trees)
    except RefreshFailed as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

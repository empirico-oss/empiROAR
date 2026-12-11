#!/usr/bin/env python3
"""Refresh the REGENIE side of the LOCO oracle.

Calls the cohort planter and the two projectors. Does not edit them. Invokes
REGENIE step 1 (quantitative and binary) and step 2 (quantitative) at
``constants.BLOCK_SIZE``, then PLINK 2 ``--glm`` on the quantitative phenotype
for the causal site. Writes

- ``fixtures/expected_qt_effects.json``
- ``fixtures/expected_loco.json``

A missing tree, a missing simulation extension, a missing REGENIE binary, a
missing PLINK 2, or a REGENIE refusal is a non-zero exit. There is no
``--allow-missing-tools``. A refusal does not write a partial snapshot.

REGENIE lookup is ``REGENIE_BIN``, then ``regenie`` on ``PATH``, then the
checked-in x86_64 binary under ``tests/end_to_end_tests/external_bins``. PLINK 2
lookup is ``PLINK2``, then ``plink2`` on ``PATH``, then ``/usr/local/bin/plink2``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
# The simulation extra is a namespace package. A worktree that has not built
# the extension still imports if a sibling checkout already produced the
# arm64 module; the import itself is what fails the refresh when neither exists.
_SIMULATION = ROOT / "python" / "empiroar-simulation"
if _SIMULATION.is_dir():
    sys.path.insert(0, str(_SIMULATION))

from constants import BLOCK_SIZE, PLANTED_BETA  # noqa: E402
from genotype_source import GenotypeSourceFailed, load  # noqa: E402
from roar_missingness import (  # noqa: E402
    RoarMissingnessError,
    install_published_dataset,
    publish_retained_missingness,
)
from plant import plant  # noqa: E402
from project_plink import write_inputs as write_plink  # noqa: E402
from project_regenie import write_inputs as write_regenie  # noqa: E402

FIXTURES = HERE / "fixtures"
EXPECTED_QT = FIXTURES / "expected_qt_effects.json"
EXPECTED_LOCO = FIXTURES / "expected_loco.json"
# Relative to the repo root only. A developer checkout path is not a candidate.
_REGENIE_CANDIDATE = ROOT / "tests" / "end_to_end_tests" / "external_bins" / "regenie"
DEFAULT_PLINK2 = Path("/usr/local/bin/plink2")
# REGENIE step 2 and the Rust GWAS comparison share this. Not a LOCO gate.
EFFECT_REL_TOLERANCE = 1e-4
# Per-sample affine gate the WGR comparison applies. Pearson r is recorded,
# not gated. These numbers match the Rust constants. This refresh does not
# invoke WGR; tightening them rewrites expected_loco.json and fails CI until
# the Rust constants move with them.
LOCO_AFFINE_A_TOLERANCE = 0.01
LOCO_AFFINE_B_TOLERANCE = 0.02
LOCO_MAX_RESIDUAL = 0.5


class RefreshFailed(RuntimeError):
    """The refresh cannot write a snapshot. The process exits non-zero."""


def _resolve_regenie() -> Path:
    configured = os.environ.get("REGENIE_BIN")
    if configured:
        path = Path(configured)
        if not path.is_file():
            raise RefreshFailed(
                f"REGENIE_BIN={path} is missing. A missing binary is not a skip."
            )
        return path
    found = shutil.which("regenie")
    if found and Path(found).is_file():
        return Path(found)
    if _REGENIE_CANDIDATE.is_file():
        return _REGENIE_CANDIDATE
    raise RefreshFailed(
        "REGENIE binary is missing. Set REGENIE_BIN, put regenie on PATH, or restore "
        f"{_REGENIE_CANDIDATE}. A missing binary is not a skip."
    )


def _resolve_plink2() -> Path:
    configured = os.environ.get("PLINK2")
    if configured:
        path = Path(configured)
    else:
        found = shutil.which("plink2")
        path = Path(found) if found else DEFAULT_PLINK2
    if not path.is_file():
        raise RefreshFailed(
            f"PLINK 2 is missing at {path}. Set PLINK2. A missing binary is not a skip."
        )
    return path


def _tool_version(binary: Path) -> str:
    """Banner version. ``--version`` exits 0 and prints one line; the banner is the fallback."""
    completed = subprocess.run(
        [str(binary), "--version"],
        check=False,
        capture_output=True,
        text=True,
    )
    text = (completed.stdout or "") + (completed.stderr or "")
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    raise RefreshFailed(
        f"{binary} --version produced no version line (exit {completed.returncode})"
    )


def _run(argv: list[str], log_path: Path) -> str:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(argv, check=False, capture_output=True, text=True)
    log_path.write_text(completed.stdout + completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        tail = (completed.stdout + completed.stderr)[-2000:]
        raise RefreshFailed(
            f"{argv[0]} exited {completed.returncode}. Log: {log_path}\n{tail}"
        )
    return log_path.read_text(encoding="utf-8")


def _read_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise RefreshFailed(f"{path} is empty")
    header = lines[0].lstrip("#").split()
    rows = []
    for line in lines[1:]:
        if not line.strip():
            continue
        cells = line.split()
        if len(cells) != len(header):
            raise RefreshFailed(
                f"{path} row has {len(cells)} cells, header has {len(header)}: {line[:120]}"
            )
        rows.append(dict(zip(header, cells, strict=True)))
    if not rows:
        raise RefreshFailed(f"{path} has a header and no rows")
    return header, rows


def _float(row: dict[str, str], column: str) -> float:
    value = float(row[column])
    if value != value or value in (float("inf"), float("-inf")):
        raise RefreshFailed(f"{column} is not finite: {row}")
    return value


def _regenie_step1(
    binary: Path,
    work: Path,
    *,
    trait: str,
    pheno_col: str,
    bed_prefix: Path,
    pheno: Path,
    covar: Path,
    keep: Path,
) -> Path:
    out = work / "regenie" / trait / "step1"
    out.mkdir(parents=True, exist_ok=True)
    prefix = out / f"{trait}_step1"
    argv = [
        str(binary),
        "--step",
        "1",
        "--bed",
        str(bed_prefix),
        "--phenoFile",
        str(pheno),
        "--covarFile",
        str(covar),
        "--phenoCol",
        pheno_col,
        "--covarCol",
        "cov",
        "--keep",
        str(keep),
        f"--{trait}",
        "--bsize",
        str(BLOCK_SIZE),
        "--threads",
        "1",
        "--lowmem",
        "--out",
        str(prefix),
    ]
    _run(argv, out / "step1.log")
    loco = Path(f"{prefix}_1.loco")
    pred = Path(f"{prefix}_pred.list")
    if not loco.is_file() or not pred.is_file():
        raise RefreshFailed(
            f"REGENIE {trait} step 1 did not write {loco.name} and {pred.name}"
        )
    return loco


def _regenie_step2_qt(
    binary: Path,
    work: Path,
    *,
    bed_prefix: Path,
    pheno: Path,
    covar: Path,
    keep: Path,
    pred: Path,
) -> Path:
    out = work / "regenie" / "qt" / "step2"
    out.mkdir(parents=True, exist_ok=True)
    prefix = out / "qt_step2"
    argv = [
        str(binary),
        "--step",
        "2",
        "--bed",
        str(bed_prefix),
        "--phenoFile",
        str(pheno),
        "--covarFile",
        str(covar),
        "--phenoCol",
        "qt",
        "--covarCol",
        "cov",
        "--keep",
        str(keep),
        "--pred",
        str(pred),
        "--qt",
        "--bsize",
        str(BLOCK_SIZE),
        "--minMAC",
        "0.5",
        "--threads",
        "1",
        "--out",
        str(prefix),
    ]
    _run(argv, out / "step2.log")
    written = Path(f"{prefix}_qt.regenie")
    if not written.is_file():
        raise RefreshFailed(f"REGENIE step 2 did not write {written}")
    return written


def _plink_glm(
    plink2: Path, work: Path, *, bed_prefix: Path, pheno: Path, covar: Path
) -> Path:
    out = work / "plink_glm"
    out.mkdir(parents=True, exist_ok=True)
    argv = [
        str(plink2),
        "--bfile",
        str(bed_prefix),
        "--pheno",
        str(pheno),
        "--pheno-name",
        "qt",
        "--covar",
        str(covar),
        "--covar-name",
        "cov",
        "--glm",
        "omit-ref",
        "hide-covar",
        "--out",
        str(out / "qt"),
    ]
    _run(argv, out / "plink2.log")
    written = out / "qt.qt.glm.linear"
    if not written.is_file():
        raise RefreshFailed(f"PLINK 2 did not write {written}")
    return written


def _parse_loco(
    path: Path, sample_ids: tuple[str, ...], kept_chroms: tuple[str, ...]
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """REGENIE writes one row per chromosome, samples as columns named ``FID_IID``.

    A two-chromosome BED still gets a row for every autosome plus X. Chromosomes
    with no variants are the whole-genome prediction (leaving an empty chromosome
    out drops nothing), so they are identical to each other. The snapshot keeps
    the chromosomes that have variants. The identical empty rows are checked and
    then omitted; they are not a second LOCO.
    """
    text = path.read_text(encoding="utf-8").splitlines()
    if len(text) < 2:
        raise RefreshFailed(f"{path} has no chromosome rows")
    header = text[0].split()
    if header[0] != "FID_IID":
        raise RefreshFailed(f"{path} header does not start with FID_IID")
    expected = [f"0_{sample_id}" for sample_id in sample_ids]
    if header[1:] != expected:
        raise RefreshFailed(
            f"{path} sample columns do not match the planted sample order "
            f"({len(header) - 1} columns, {len(expected)} samples)"
        )
    parsed: dict[str, list[float]] = {}
    for line in text[1:]:
        if not line.strip():
            continue
        cells = line.split()
        if len(cells) != len(header):
            raise RefreshFailed(
                f"{path} chromosome row has {len(cells)} cells, header has {len(header)}"
            )
        chrom = f"chr{cells[0]}"
        if chrom in parsed:
            raise RefreshFailed(f"{path} repeats chromosome {chrom}")
        values = [float(raw) for raw in cells[1:]]
        if any(
            value != value or value in (float("inf"), float("-inf")) for value in values
        ):
            raise RefreshFailed(f"{path} {chrom} has a non-finite offset")
        parsed[chrom] = values
    missing = [chrom for chrom in kept_chroms if chrom not in parsed]
    if missing:
        raise RefreshFailed(f"{path} is missing chromosome rows {missing}")
    empty = [chrom for chrom in parsed if chrom not in kept_chroms]
    if empty:
        first = parsed[empty[0]]
        for chrom in empty[1:]:
            if parsed[chrom] != first:
                raise RefreshFailed(
                    f"{path} empty chromosome {chrom} is not identical to {empty[0]}"
                )
        for chrom in kept_chroms:
            if parsed[chrom] == first:
                raise RefreshFailed(
                    f"{path} {chrom} matches the empty-chromosome prediction; "
                    "it is not a leave-one-chromosome-out"
                )
    rows: list[dict[str, object]] = []
    for chrom in kept_chroms:
        for sample_id, value in zip(sample_ids, parsed[chrom], strict=True):
            rows.append(
                {
                    "phenotype_id": None,  # filled by the caller
                    "chrom": chrom,
                    "sample_id": sample_id,
                    "loco_offset": value,
                }
            )
    note = {
        "emitted_chromosomes": list(parsed),
        "kept_chromosomes": list(kept_chroms),
        "omitted_empty_chromosomes": empty,
        "empty_chromosomes_identical": bool(empty),
        "note": (
            "REGENIE writes a row for every chromosome it knows, including ones "
            "absent from the BED. Those rows are the whole-genome prediction and "
            "are identical to each other. The snapshot keeps the chromosomes that "
            "have variants."
        ),
    }
    return rows, note


def _effect_rows(
    regenie_rows: list[dict[str, str]],
    plink_by_id: dict[str, dict[str, str]],
    cohort,
) -> list[dict[str, object]]:
    genotypes = cohort.genotypes
    by_position = {genotypes.positions[i]: i for i in range(genotypes.n_sites)}
    written: list[dict[str, object]] = []
    for row in regenie_rows:
        position = int(row["GENPOS"])
        index = by_position.get(position)
        if index is None:
            raise RefreshFailed(
                f"REGENIE GENPOS {position} is not in the planted matrix"
            )
        variant_id = genotypes.variant_id(index)
        allele1 = row["ALLELE1"]
        allele0 = row["ALLELE0"]
        alt = genotypes.alts[index]
        ref = genotypes.refs[index]
        if {allele0, allele1} != {ref, alt}:
            raise RefreshFailed(
                f"{variant_id}: REGENIE alleles {allele0}/{allele1} are not {ref}/{alt}"
            )
        # GWAS reports the stored ALT. REGENIE reports ALLELE1. The sign is
        # the mapping; the magnitude is what the relative tolerance covers.
        sign = 1.0 if allele1 == alt else -1.0
        plink = plink_by_id.get(row["ID"])
        if plink is None:
            raise RefreshFailed(f"PLINK 2 has no row for REGENIE ID {row['ID']}")
        plink_a1 = plink["A1"]
        plink_sign = 1.0 if plink_a1 == alt else -1.0
        if plink_a1 not in (ref, alt):
            raise RefreshFailed(f"{variant_id}: PLINK A1 {plink_a1} is not {ref}/{alt}")
        beta = sign * _float(row, "BETA")
        se = _float(row, "SE")
        plink_beta = plink_sign * _float(plink, "BETA")
        plink_se = _float(plink, "SE")
        written.append(
            {
                "variant_id": variant_id,
                "chrom": genotypes.chroms[index],
                "position": position,
                "ref": ref,
                "alt": alt,
                "role": genotypes.roles[index],
                "reference_swapped": bool(genotypes.reference_swapped[index]),
                "regenie_id": row["ID"],
                "regenie_allele1": allele1,
                "regenie_allele0": allele0,
                "allele_sign_to_alt": sign,
                "beta": beta,
                "se": se,
                "chi_square": _float(row, "CHISQ"),
                "a1_freq": _float(row, "A1FREQ"),
                "n": int(row["N"]),
                "plink_a1": plink_a1,
                "plink_beta_alt": plink_beta,
                "plink_se": plink_se,
                "plink_t_stat": plink_sign * _float(plink, "T_STAT"),
                "causal": genotypes.roles[index] == "causal",
            }
        )
    return written


def _summarize_loco(rows: list[dict[str, object]]) -> dict[str, object]:
    by_chrom: dict[str, list[float]] = {}
    for row in rows:
        by_chrom.setdefault(str(row["chrom"]), []).append(float(row["loco_offset"]))
    summary: dict[str, object] = {}
    for chrom, values in by_chrom.items():
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        summary[chrom] = {
            "n": len(values),
            "mean": mean,
            "variance": variance,
            "min": min(values),
            "max": max(values),
        }
    return summary


def _write(path: Path, document: dict[str, object]) -> None:
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def refresh(work: Path, trees: Path) -> None:
    regenie = _resolve_regenie()
    plink2 = _resolve_plink2()
    regenie_version = _tool_version(regenie)
    plink_version = _tool_version(plink2)
    if "v4.1" not in regenie_version:
        raise RefreshFailed(
            f"REGENIE version {regenie_version!r} is not the v4.1 this oracle records"
        )

    try:
        genotypes = load(trees, work / "roar")
    except GenotypeSourceFailed as exc:
        raise RefreshFailed(str(exc)) from exc
    cohort = plant(genotypes.matrix, noise_scale=0.25)
    if cohort.block_size != BLOCK_SIZE:
        raise RefreshFailed(
            f"planter block_size {cohort.block_size} is not {BLOCK_SIZE}"
        )
    plink = write_plink(work / "plink", cohort)
    regenie_inputs = write_regenie(
        work / "regenie_inputs", cohort, bed_prefix=plink["bed"].with_suffix("")
    )
    bed_prefix = plink["bed"].with_suffix("")
    dosage_sha = cohort.dosage_sha256()

    qt_loco = _regenie_step1(
        regenie,
        work,
        trait="qt",
        pheno_col="qt",
        bed_prefix=bed_prefix,
        pheno=regenie_inputs["pheno"],
        covar=regenie_inputs["covar"],
        keep=regenie_inputs["keep"],
    )
    bt_loco = _regenie_step1(
        regenie,
        work,
        trait="bt",
        pheno_col="bt",
        bed_prefix=bed_prefix,
        pheno=regenie_inputs["pheno"],
        covar=regenie_inputs["covar"],
        keep=regenie_inputs["keep"],
    )
    step2 = _regenie_step2_qt(
        regenie,
        work,
        bed_prefix=bed_prefix,
        pheno=regenie_inputs["pheno"],
        covar=regenie_inputs["covar"],
        keep=regenie_inputs["keep"],
        pred=qt_loco.with_name("qt_step1_pred.list"),
    )
    glm = _plink_glm(
        plink2,
        work,
        bed_prefix=bed_prefix,
        pheno=plink["pheno"],
        covar=plink["covar"],
    )

    _, regenie_rows = _read_table(step2)
    _, plink_rows = _read_table(glm)
    plink_by_id = {row["ID"]: row for row in plink_rows}
    effects = _effect_rows(regenie_rows, plink_by_id, cohort)
    causal = [row for row in effects if row["causal"]]
    if len(causal) != 1:
        raise RefreshFailed(f"expected one causal effect row, found {len(causal)}")
    causal_row = causal[0]
    distance = abs(float(causal_row["beta"]) - PLANTED_BETA)

    kept_chroms = tuple(dict.fromkeys(cohort.genotypes.chroms))
    qt_rows, qt_chrom_note = _parse_loco(qt_loco, cohort.sample_ids, kept_chroms)
    bt_rows, bt_chrom_note = _parse_loco(bt_loco, cohort.sample_ids, kept_chroms)
    if (
        qt_chrom_note["omitted_empty_chromosomes"]
        != bt_chrom_note["omitted_empty_chromosomes"]
    ):
        raise RefreshFailed("QT and BT LOCO files omit different empty chromosomes")
    for row in qt_rows:
        row["phenotype_id"] = "qt"
    for row in bt_rows:
        row["phenotype_id"] = "bt"
    loco_rows = qt_rows + bt_rows
    chroms = list(kept_chroms)
    if [str(row["chrom"]) for row in loco_rows[: cohort.n_samples]] != [
        "chr1"
    ] * cohort.n_samples:
        raise RefreshFailed("LOCO rows are not grouped by chromosome in planted order")
    per_trait = cohort.n_samples * 2
    if len(qt_rows) != per_trait or len(bt_rows) != per_trait:
        raise RefreshFailed(
            f"LOCO row counts qt={len(qt_rows)} bt={len(bt_rows)}, expected {per_trait}"
        )

    qt_summary = _summarize_loco(qt_rows)
    bt_summary = _summarize_loco(bt_rows)
    # Both traits on this seed are near zero on chr1 and far from zero on chr2.
    # That is the measurement Level 0 scale / offset_null has to explain. It is
    # recorded, not asserted as a scaler change.
    centering = {
        trait: {
            chrom: {
                "mean": stats["mean"],
                "abs_mean": abs(float(stats["mean"])),
                "near_zero": abs(float(stats["mean"])) < 0.05,
            }
            for chrom, stats in summary.items()
        }
        for trait, summary in (("qt", qt_summary), ("bt", bt_summary))
    }

    step1_argv = [
        "--step",
        "1",
        "--bed",
        "cohort",
        "--phenoFile",
        "phenotype.txt",
        "--covarFile",
        "covariates.txt",
        "--phenoCol",
        "qt|bt",
        "--covarCol",
        "cov",
        "--keep",
        "keep_samples.txt",
        "--qt|--bt",
        "--bsize",
        str(BLOCK_SIZE),
        "--threads",
        "1",
        "--lowmem",
    ]
    step2_argv = [
        "--step",
        "2",
        "--bed",
        "cohort",
        "--phenoFile",
        "phenotype.txt",
        "--covarFile",
        "covariates.txt",
        "--phenoCol",
        "qt",
        "--covarCol",
        "cov",
        "--keep",
        "keep_samples.txt",
        "--pred",
        "qt_step1_pred.list",
        "--qt",
        "--bsize",
        str(BLOCK_SIZE),
        "--minMAC",
        "0.5",
        "--threads",
        "1",
    ]
    plink_argv = [
        "--bfile",
        "cohort",
        "--pheno",
        "cohort.pheno",
        "--pheno-name",
        "qt",
        "--covar",
        "cohort.cov",
        "--covar-name",
        "cov",
        "--glm",
        "omit-ref",
        "hide-covar",
    ]

    qt_document = {
        "tool": "regenie",
        "tool_version": regenie_version,
        "command": step2_argv,
        "dosage_sha256": dosage_sha,
        "columns": [
            "variant_id",
            "chrom",
            "position",
            "ref",
            "alt",
            "role",
            "reference_swapped",
            "regenie_id",
            "regenie_allele1",
            "regenie_allele0",
            "allele_sign_to_alt",
            "beta",
            "se",
            "chi_square",
            "a1_freq",
            "n",
            "plink_a1",
            "plink_beta_alt",
            "plink_se",
            "plink_t_stat",
            "causal",
        ],
        "rows": effects,
        "tolerance": {"rel": EFFECT_REL_TOLERANCE, "abs_floor": 1e-6},
        "planted_beta": PLANTED_BETA,
        "planted_beta_is_not_expected_mle": True,
        "causal_variant_id": causal_row["variant_id"],
        "causal_beta_alt": causal_row["beta"],
        "causal_se": causal_row["se"],
        "distance_to_planted_beta": distance,
        "plink": {
            "tool": "plink2",
            "tool_version": plink_version,
            "command": plink_argv,
            "note": (
                "Ordinary least squares with the covariate and no LOCO offset. "
                "Recorded so the REGENIE step-2 beta can be told apart from the "
                "marginal MLE. Not the comparison target."
            ),
        },
        "n_samples": cohort.n_samples,
        "n_sites": cohort.genotypes.n_sites,
        "block_size": BLOCK_SIZE,
        "noise_scale": 0.25,
    }
    loco_document = {
        "tool": "regenie",
        "tool_version": regenie_version,
        "command": step1_argv,
        "dosage_sha256": dosage_sha,
        "columns": ["phenotype_id", "chrom", "sample_id", "loco_offset"],
        "rows": loco_rows,
        "tolerance": {
            "affine_a_abs": LOCO_AFFINE_A_TOLERANCE,
            "affine_b_abs": LOCO_AFFINE_B_TOLERANCE,
            "max_residual": LOCO_MAX_RESIDUAL,
            "note": (
                "5,200 samples, so REGENIE binary step 1 stays on 5-fold CV. "
                "Measured 2026-10-05: |b-1| is at most 0.0053 and |a| is under "
                "0.001. affine_b_abs 0.02 and max_residual 0.5 fail a drift "
                "from that fit (observed max residual 0.243 on binary chr2). "
                "Pearson r is printed, not gated."
            ),
        },
        "n_samples": cohort.n_samples,
        "chromosomes": chroms,
        "block_size": BLOCK_SIZE,
        "traits": ["qt", "bt"],
        "summary": {"qt": qt_summary, "bt": bt_summary},
        "centering": centering,
        "chromosome_emission": qt_chrom_note,
        "case_count": cohort.case_count,
        "planted_log_or": cohort.planted_log_or,
        "planted_log_or_is_not_expected_mle": True,
        "binary_loco_note": (
            "Binary .loco is the Level 0 scale and offset_null measurement. "
            "centering records whether each chromosome mean is near 0."
        ),
    }
    # Hash the dosage payload the planter hashed, so a later reader can recompute it.
    payload = "\n".join(
        f"{genotypes.matrix.variant_id(index)}\t"
        + ",".join(
            "." if dosage is None else str(dosage)
            for dosage in genotypes.matrix.dosages[index]
        )
        for index in range(genotypes.matrix.n_sites)
    ).encode("utf-8")
    if hashlib.sha256(payload).hexdigest() != dosage_sha:
        raise RefreshFailed("dosage hash recomputation disagreed with PlantedCohort")

    # The BED was written from the one-site mask. Copy that mask onto the
    # unmasked ingest and refuse the snapshot if the ROAR no longer hashes
    # to the matrix REGENIE and PLINK just saw.
    retained = {
        genotypes.matrix.variant_id(index): {
            sample
            for sample, dosage in enumerate(genotypes.matrix.dosages[index])
            if dosage is None
        }
        for index in range(genotypes.matrix.n_sites)
        if any(dosage is None for dosage in genotypes.matrix.dosages[index])
    }
    roar = work / "roar" / "cohort.roar"
    try:
        publish_retained_missingness(roar, retained, dosage_sha, cohort.n_samples)
        staged_parent = work / "published"
        staged_parent.mkdir(parents=True, exist_ok=True)
        staged = staged_parent / "cohort.roar.staged"
        if staged.exists():
            shutil.rmtree(staged)
        shutil.copytree(roar, staged)
        install_published_dataset(staged, FIXTURES / "cohort.roar")
    except RoarMissingnessError as exc:
        raise RefreshFailed(str(exc)) from exc

    FIXTURES.mkdir(parents=True, exist_ok=True)
    _write(EXPECTED_QT, qt_document)
    _write(EXPECTED_LOCO, loco_document)
    print(
        f"wrote {EXPECTED_QT.name} sites={len(effects)} "
        f"causal_beta={causal_row['beta']:.6g} distance_to_planted={distance:.6g}"
    )
    print(
        f"wrote {EXPECTED_LOCO.name} rows={len(loco_rows)} "
        f"qt_chr1_mean={qt_summary['chr1']['mean']:.6g} "
        f"qt_chr2_mean={qt_summary['chr2']['mean']:.6g} "
        f"bt_chr1_mean={bt_summary['chr1']['mean']:.6g} "
        f"bt_chr2_mean={bt_summary['chr2']['mean']:.6g}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument(
        "--trees",
        type=Path,
        default=FIXTURES / "cohort.trees",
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

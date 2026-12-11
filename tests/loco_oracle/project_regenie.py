"""REGENIE phenotype and covariate text for a planted LOCO cohort.

Does not invoke REGENIE. A later stream resolves the binary and exits
non-zero when it is missing. There is no ``--allow-missing-tools``.

File layout matches the step-1 invocation in
``tests/end_to_end_tests/regenie/run_qt_regenie.sh``: space-separated
``FID IID`` phenotype and covariate files, one column each, plus a keep
list. ``--bsize`` is the shared ``BLOCK_SIZE`` constant (10), not 1000.

The reference swap is a label in ``regenie_layout.json``. This writer does
not edit dosages and does not invent a swap the simulation pass did not
produce. REGENIE reads the BED the PLINK projector wrote; point ``--bed``
at that prefix.
"""

from __future__ import annotations

import json
from pathlib import Path

from constants import BINARY_NAME, BLOCK_SIZE, QUANTITATIVE_NAME, REFERENCE_SWAPPED_ROLE
from plant import PlantedCohort


def write_phenotype(path: Path, cohort: PlantedCohort) -> None:
    lines = [f"FID IID {QUANTITATIVE_NAME} {BINARY_NAME}"]
    for index, sample_id in enumerate(cohort.sample_ids):
        lines.append(
            f"0 {sample_id} {cohort.quantitative[index]:.8g} {cohort.binary[index]}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_covariate(path: Path, cohort: PlantedCohort) -> None:
    lines = [f"FID IID {cohort.covariate_name}"]
    for sample_id, value in zip(cohort.sample_ids, cohort.covariate, strict=True):
        lines.append(f"0 {sample_id} {value:.8g}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_keep(path: Path, cohort: PlantedCohort) -> None:
    lines = [f"0 {sample_id}" for sample_id in cohort.sample_ids]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_layout(path: Path, cohort: PlantedCohort, bed_prefix: Path | None) -> None:
    swapped = [
        cohort.genotypes.variant_id(index)
        for index, flag in enumerate(cohort.genotypes.reference_swapped)
        if flag or cohort.genotypes.roles[index] == REFERENCE_SWAPPED_ROLE
    ]
    document = {
        "block_size": BLOCK_SIZE,
        "bsize_flag": str(BLOCK_SIZE),
        "pheno_col_qt": QUANTITATIVE_NAME,
        "pheno_col_bt": BINARY_NAME,
        "covar_col": cohort.covariate_name,
        "bed_prefix": None if bed_prefix is None else str(bed_prefix),
        "reference_swapped_variant_ids": swapped,
        "reference_swap_produced": bool(swapped),
        "reference_swap_note": (
            "Label only. If reference_swap_produced is false, the simulation "
            "reference pass produced no swapped row. This projector did not "
            "invent one and did not edit dosages."
        ),
        "step1_qt": [
            "--step",
            "1",
            "--qt",
            "--bsize",
            str(BLOCK_SIZE),
            "--phenoCol",
            QUANTITATIVE_NAME,
            "--covarCol",
            cohort.covariate_name,
        ],
        "step1_bt": [
            "--step",
            "1",
            "--bt",
            "--bsize",
            str(BLOCK_SIZE),
            "--phenoCol",
            BINARY_NAME,
            "--covarCol",
            cohort.covariate_name,
        ],
        "planted_beta": cohort.planted_beta,
        "planted_log_or": cohort.planted_log_or,
        "planted_log_or_is_not_expected_mle": True,
        "case_count": cohort.case_count,
        "n_samples": cohort.n_samples,
    }
    path.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_inputs(
    directory: Path,
    cohort: PlantedCohort,
    *,
    bed_prefix: Path | None = None,
) -> dict[str, Path]:
    """Write REGENIE text inputs. Does not invoke the binary."""
    directory.mkdir(parents=True, exist_ok=True)
    pheno = directory / "phenotype.txt"
    covar = directory / "covariates.txt"
    keep = directory / "keep_samples.txt"
    layout = directory / "regenie_layout.json"
    write_phenotype(pheno, cohort)
    write_covariate(covar, cohort)
    write_keep(keep, cohort)
    write_layout(layout, cohort, bed_prefix)
    written = {"pheno": pheno, "covar": covar, "keep": keep, "layout": layout}
    return written

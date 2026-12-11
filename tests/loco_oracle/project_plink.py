"""PLINK file layout for a planted LOCO cohort.

Writes BED/BIM/FAM and the PLINK phenotype file the field oracle writes,
without importing ``gwas_field_oracle`` (that package owns the frozen
64-sample cohort). Dosages are ALT counts. BIM A1 is the counted allele.

A reference-swapped site is a label, not a dosage edit. When the simulation
reference pass produced one, BIM A1 is the stored REF (the base the FASTA
holds) and A2 is the stored ALT, which is the orientation ``--reference``
marks swapped. When it produced none, every site keeps A1 = ALT and the
written ``plink_layout.json`` records ``reference_swap_produced: false``.
This module does not shell out. A later stream resolves PLINK and exits
non-zero if the binary is missing.
"""

from __future__ import annotations

import json
from pathlib import Path

from constants import BLOCK_SIZE, REFERENCE_SWAPPED_ROLE
from plant import PlantedCohort

PLINK_MAGIC = bytes((0x6C, 0x1B, 0x01))


def bed_code(dosage: int | None) -> int:
    """PLINK 1 bed code. ``None`` is missing. 2 ALT copies is hom A1 when A1 is ALT."""
    if dosage is None:
        return 0b01
    if dosage == 0:
        return 0b11
    if dosage == 1:
        return 0b10
    if dosage == 2:
        return 0b00
    raise ValueError(f"dosage must be 0, 1, 2, or missing, got {dosage}")


def _set_call(variant: bytearray, sample: int, code: int) -> None:
    byte_index = sample // 4
    shift = (sample % 4) * 2
    variant[byte_index] = (variant[byte_index] & ~(0x3 << shift)) | (code << shift)


def _a1_a2(cohort: PlantedCohort, index: int) -> tuple[str, str, bool]:
    """Return ``(A1, A2, swapped_label)``.

    A1 is the counted allele and equals the dosage allele: stored ALT, which
    on a swapped row is the ancestral allele (the reference alignment stored
    REF as the derived base). The swap is a label in the layout JSON. It is
    not a dosage rewrite, and BIM is not inverted to invent a swap PLINK
    would then disagree with.
    """
    genotypes = cohort.genotypes
    swapped = bool(genotypes.reference_swapped[index]) or (
        genotypes.roles[index] == REFERENCE_SWAPPED_ROLE
    )
    return genotypes.alts[index], genotypes.refs[index], swapped


def write_bed(path: Path, cohort: PlantedCohort) -> None:
    n = cohort.n_samples
    bytes_per_variant = (n + 3) // 4
    payload = bytearray()
    for dosages in cohort.genotypes.dosages:
        raw = bytearray([0xFF]) * bytes_per_variant
        for sample, dosage in enumerate(dosages):
            _set_call(raw, sample, bed_code(dosage))
        payload.extend(raw)
    path.write_bytes(PLINK_MAGIC + payload)


def write_bim(path: Path, cohort: PlantedCohort) -> None:
    lines: list[str] = []
    for index in range(cohort.genotypes.n_sites):
        a1, a2, _swapped = _a1_a2(cohort, index)
        chrom = cohort.genotypes.chroms[index].removeprefix("chr")
        position = cohort.genotypes.positions[index]
        variant_id = f"{chrom}:{position}:{a1}:{a2}"
        lines.append(f"{chrom}\t{variant_id}\t0\t{position}\t{a1}\t{a2}\n")
    path.write_text("".join(lines), encoding="utf-8")


def write_fam(path: Path, cohort: PlantedCohort) -> None:
    lines = [f"0\t{sample_id}\t0\t0\t0\t-9\n" for sample_id in cohort.sample_ids]
    path.write_text("".join(lines), encoding="utf-8")


def write_phenotype(path: Path, cohort: PlantedCohort) -> None:
    """FID IID header. ``bt`` is the third column so PLINK 1.9 ``--pheno`` reads it."""
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"FID IID {cohort.binary_name} {cohort.quantitative_name}\n")
        for index, sample_id in enumerate(cohort.sample_ids):
            handle.write(
                f"0 {sample_id} {cohort.binary[index]} {cohort.quantitative[index]:.8g}\n"
            )


def write_covariate(path: Path, cohort: PlantedCohort) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"FID IID {cohort.covariate_name}\n")
        for sample_id, value in zip(cohort.sample_ids, cohort.covariate, strict=True):
            handle.write(f"0 {sample_id} {value:.8g}\n")


def write_layout(path: Path, cohort: PlantedCohort, *, bed_written: bool) -> None:
    sites = []
    for index in range(cohort.genotypes.n_sites):
        a1, a2, swapped = _a1_a2(cohort, index)
        sites.append(
            {
                "variant_id": cohort.genotypes.variant_id(index),
                "chrom": cohort.genotypes.chroms[index],
                "position": cohort.genotypes.positions[index],
                "a1": a1,
                "a2": a2,
                "reference_swapped_label": swapped,
                "role": cohort.genotypes.roles[index],
            }
        )
    document = {
        "format": "plink1-bed" if bed_written else "dosage-table",
        "bed_written": bed_written,
        "block_size": BLOCK_SIZE,
        "reference_swap_produced": any(
            site["reference_swapped_label"] for site in sites
        ),
        "reference_swap_note": (
            "reference_swapped_label is the simulation alignment flag "
            "(encoded_allele_is_alt false). BIM A1 stays the dosage allele. "
            "Dosages were not edited. If reference_swap_produced is false, "
            "the reference pass produced no swapped row and this projector "
            "did not invent one."
        ),
        "conversion_command": (
            None
            if bed_written
            else "plink2 --import-dosage dosage.tsv noheader --fam cohort.fam --out cohort"
        ),
        "sites": sites,
    }
    path.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_inputs(directory: Path, cohort: PlantedCohort) -> dict[str, Path]:
    """Write BED/BIM/FAM, phenotype, and covariate. BED is written in-process.

    No plink2 invocation. The BED writer is the same SNP-major layout
    ``tests/gwas_field_oracle/plink.py`` writes. A later stream that shells
    out to PLINK must exit non-zero when the binary is missing; this function
    does not.
    """
    directory.mkdir(parents=True, exist_ok=True)
    bed = directory / "cohort.bed"
    bim = directory / "cohort.bim"
    fam = directory / "cohort.fam"
    pheno = directory / "cohort.pheno"
    covar = directory / "cohort.cov"
    layout = directory / "plink_layout.json"
    write_bed(bed, cohort)
    write_bim(bim, cohort)
    write_fam(fam, cohort)
    write_phenotype(pheno, cohort)
    write_covariate(covar, cohort)
    write_layout(layout, cohort, bed_written=True)
    return {
        "bed": bed,
        "bim": bim,
        "fam": fam,
        "pheno": pheno,
        "covar": covar,
        "layout": layout,
    }

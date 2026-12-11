"""PLINK inputs and PLINK output for the field oracle.

Writes the bed/bim/fam, the PLINK phenotype file, and the FASTA. Does not
write the parquet phenotype: that writer belongs to the runner, from the same
planted values.
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from gwas_field_oracle.cohort import CHROM, N_SAMPLES, Cohort, Site, plant
from gwas_field_oracle.expected import build, write as write_expected

PLINK_MAGIC = bytes((0x6C, 0x1B, 0x01))
# PLINK 2.0.0-a.7.4 rejects ``--fisher``. The representable 2x2 is scored with
# PLINK 1.9 ``--assoc fisher`` when that binary can be resolved.
# ``firth-fallback`` is PLINK's default and is left on the command. The Rust
# comparison forces ``firth_threshold`` 0 and SPA off, so it does not cover
# Firth. ``cols=+beta`` is required: the logistic default is OR, not BETA.
PLINK2_GLM = (
    "--glm",
    "cols=+a1freq,+a1freqcc,+beta,+tz",
    "allow-no-covars",
    "firth-fallback",
)


class PlinkUnavailable(RuntimeError):
    """PLINK 2 could not be resolved."""


@dataclass(frozen=True)
class PlinkOutputs:
    binary_rows: tuple[dict[str, str], ...]
    quantitative_rows: tuple[dict[str, str], ...]
    fisher_rows: tuple[dict[str, str], ...]


def resolve_plink2() -> Path:
    configured = os.environ.get("PLINK2")
    if configured:
        path = Path(configured)
        if path.is_file() and os.access(path, os.X_OK):
            return path
        raise PlinkUnavailable(f"PLINK2={configured} is not an executable")
    found = shutil.which("plink2")
    if found:
        return Path(found)
    raise PlinkUnavailable(
        "PLINK 2 was not found (PLINK2 unset and plink2 not on PATH)"
    )


def resolve_plink19() -> Path | None:
    """Optional. Absence does not hide a missing PLINK 2."""
    configured = os.environ.get("PLINK19")
    if configured:
        path = Path(configured)
        return path if path.is_file() and os.access(path, os.X_OK) else None
    found = shutil.which("plink") or shutil.which("plink1.9")
    return Path(found) if found else None


def _set_call(variant: bytearray, sample: int, code: int) -> None:
    byte_index = sample // 4
    shift = (sample % 4) * 2
    variant[byte_index] = (variant[byte_index] & ~(0x3 << shift)) | (code << shift)


def bed_code(dosage: int | None) -> int:
    """PLINK 1 bed code. ``None`` is missing. Dosage is the ALT count, and the
    BIM writes A1 = ALT, so 2 ALT copies is hom A1."""
    if dosage is None:
        return 0b01
    if dosage == 0:
        return 0b11
    if dosage == 1:
        return 0b10
    if dosage == 2:
        return 0b00
    raise ValueError(f"dosage must be 0, 1, 2, or missing, got {dosage}")


def write_bed(path: Path, sites: tuple[Site, ...]) -> None:
    bytes_per_variant = (N_SAMPLES + 3) // 4
    payload = bytearray()
    for site in sites:
        raw = bytearray([0xFF]) * bytes_per_variant
        for sample, dosage in enumerate(site.dosages):
            _set_call(raw, sample, bed_code(dosage))
        payload.extend(raw)
    path.write_bytes(PLINK_MAGIC + payload)


def write_bim(path: Path, sites: tuple[Site, ...]) -> None:
    lines = [
        f"{CHROM}\t{site.bim_id}\t0\t{site.position}\t{site.bim_a1}\t{site.bim_a2}\n"
        for site in sites
    ]
    path.write_text("".join(lines))


def write_fam(path: Path, cohort: Cohort) -> None:
    lines = [f"0\t{sample_id}\t0\t0\t0\t-9\n" for sample_id in cohort.sample_ids]
    path.write_text("".join(lines))


def write_plink_phenotype(path: Path, cohort: Cohort) -> None:
    """FID IID header. Same planted values as the parquet phenotype, different file.

    PLINK 2 reads the header names. PLINK 1.9 ``--pheno`` reads the third
    column and does not, so ``bt`` stays the third column.
    """
    with path.open("w") as handle:
        handle.write("FID IID bt qt\n")
        for index, sample_id in enumerate(cohort.sample_ids):
            binary = "NA" if cohort.binary[index] is None else str(cohort.binary[index])
            quantitative = (
                "NA"
                if cohort.quantitative[index] is None
                else f"{cohort.quantitative[index]:.8g}"
            )
            handle.write(f"0 {sample_id} {binary} {quantitative}\n")


def write_fasta(fasta: Path, sequence: str) -> None:
    header = f">{CHROM}\n"
    fasta.write_text(f"{header}{sequence}\n")
    width = len(sequence)
    # ``ref.fa`` -> ``ref.fa.fai``. ``with_suffix`` would replace ``.fa``.
    fasta.with_name(fasta.name + ".fai").write_text(
        f"{CHROM}\t{width}\t{len(header)}\t{width}\t{width + 1}\n"
    )


def write_inputs(directory: Path, cohort: Cohort) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    bed = directory / "cohort.bed"
    bim = directory / "cohort.bim"
    fam = directory / "cohort.fam"
    pheno = directory / "cohort.pheno"
    fasta = directory / "ref.fa"
    write_bed(bed, cohort.sites)
    write_bim(bim, cohort.sites)
    write_fam(fam, cohort)
    write_plink_phenotype(pheno, cohort)
    write_fasta(fasta, cohort.reference)
    return {"bed": bed, "bim": bim, "fam": fam, "pheno": pheno, "fasta": fasta}


def _run(cmd: list[str], work: Path) -> None:
    completed = subprocess.run(
        cmd, cwd=work, check=False, text=True, capture_output=True
    )
    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout)[-2000:]
        raise RuntimeError(f"{' '.join(cmd)} failed ({completed.returncode}): {tail}")


def _read_table(path: Path, *, whitespace: bool = False) -> tuple[dict[str, str], ...]:
    with path.open(newline="") as handle:
        if not whitespace:
            return tuple(csv.DictReader(handle, delimiter="\t", skipinitialspace=True))
        header = handle.readline().split()
        rows = []
        for line in handle:
            fields = line.split()
            if len(fields) != len(header):
                raise RuntimeError(
                    f"{path} row has {len(fields)} fields, header has {len(header)}"
                )
            rows.append(dict(zip(header, fields, strict=True)))
        return tuple(rows)


def _glm_table(work: Path, prefix: str, suffix: str) -> tuple[dict[str, str], ...]:
    matches = sorted(work.glob(f"{prefix}*.{suffix}"))
    if len(matches) != 1:
        raise RuntimeError(f"expected one {suffix} under {work}, found {matches}")
    rows = [row for row in _read_table(matches[0]) if row.get("TEST", "ADD") == "ADD"]
    return tuple(rows)


def regenerate(fixture: Path, expected: Path, work: Path) -> None:
    """Write inputs, run PLINK 2, and replace expected.json. Caller resolved PLINK 2."""
    cohort = plant()
    inputs = write_inputs(fixture, cohort)
    outputs = run(resolve_plink2(), inputs, work, resolve_plink19())
    write_expected(expected, build(cohort, outputs))


def run(
    plink2: Path, inputs: dict[str, Path], work: Path, plink19: Path | None
) -> PlinkOutputs:
    work.mkdir(parents=True, exist_ok=True)
    prefix = work / "glm"
    _run(
        [
            str(plink2),
            "--bed",
            str(inputs["bed"]),
            "--bim",
            str(inputs["bim"]),
            "--fam",
            str(inputs["fam"]),
            "--pheno",
            str(inputs["pheno"]),
            "--pheno-name",
            "bt",
            "qt",
            "--1",
            *PLINK2_GLM,
            "--out",
            str(prefix),
        ],
        work,
    )
    fisher_rows: tuple[dict[str, str], ...] = ()
    if plink19 is not None:
        fisher_prefix = work / "fisher"
        try:
            _run(
                [
                    str(plink19),
                    "--bed",
                    str(inputs["bed"]),
                    "--bim",
                    str(inputs["bim"]),
                    "--fam",
                    str(inputs["fam"]),
                    "--pheno",
                    str(inputs["pheno"]),
                    "--mpheno",
                    "1",
                    "--1",
                    "--assoc",
                    "fisher",
                    "--allow-no-sex",
                    "--out",
                    str(fisher_prefix),
                ],
                work,
            )
            fisher_rows = _read_table(
                Path(str(fisher_prefix) + ".assoc.fisher"), whitespace=True
            )
        except (RuntimeError, OSError) as exc:
            # PLINK 2 already succeeded. A missing exact-test binary must not
            # hide that run; fisher_p stays null.
            print(f"PLINK 1.9 --assoc fisher skipped: {exc}", file=sys.stderr)
    return PlinkOutputs(
        binary_rows=_glm_table(work, prefix.name, "bt.glm.logistic.hybrid"),
        quantitative_rows=_glm_table(work, prefix.name, "qt.glm.linear"),
        fisher_rows=fisher_rows,
    )

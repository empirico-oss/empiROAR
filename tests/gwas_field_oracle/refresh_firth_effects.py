#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
# ]
# ///
# expected_firth_effects.json is observed output of REGENIE 4.1
# on this planted cohort. Refresh with tests/gwas_field_oracle/refresh_firth_effects.py.
"""Refresh the checked-in Firth effect summary.

Resolves the external binary through ``REGENIE`` or ``REGENIE_BIN``, then
``PATH``, then common install prefixes. A missing binary exits non-zero and
names REGENIE. This script is not called from cargo test or CI.

One BED for the cohort. One process per mode, not one process per variant.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

from gwas_field_oracle.plant_firth_cohort import (  # noqa: E402
    CHROM,
    N_SAMPLES,
    plant,
    reference_sequence,
)

# Published step-2 flags. pThresh is strictly inside (0, 1): the binary
# rejects 1, and this ceiling still forces every finite score row into Firth.
P_THRESH = "0.999999"
MODES = ("curvature", "lrt")
PREFIXES = (
    Path("/usr/local/bin/regenie"),
    Path("/usr/bin/regenie"),
    Path("/opt/regenie/regenie"),
    Path.home() / "bin" / "regenie",
    Path.home() / ".local" / "bin" / "regenie",
)


class RegenieUnavailable(RuntimeError):
    """The external binary could not be resolved."""


def resolve_regenie() -> Path:
    """Search ``REGENIE``, ``REGENIE_BIN``, ``PATH``, then common prefixes."""
    for key in ("REGENIE", "REGENIE_BIN"):
        configured = os.environ.get(key)
        if not configured:
            continue
        path = Path(configured)
        if path.is_file() and os.access(path, os.X_OK):
            return path
        raise RegenieUnavailable(
            f"{key}={configured} is not an executable REGENIE binary"
        )
    found = shutil.which("regenie")
    if found:
        return Path(found)
    for prefix in PREFIXES:
        if prefix.is_file() and os.access(prefix, os.X_OK):
            return prefix
    raise RegenieUnavailable(
        "REGENIE was not found (REGENIE and REGENIE_BIN unset, regenie not on PATH, "
        "common install prefixes absent)"
    )


def _version(binary: Path) -> str:
    result = subprocess.run(
        [str(binary), "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    text = (result.stdout or result.stderr).strip().splitlines()
    return text[0] if text else binary.name


def _bed_code(dosage: int) -> int:
    if dosage == 0:
        return 0b11
    if dosage == 1:
        return 0b10
    if dosage == 2:
        return 0b00
    raise ValueError(f"dosage must be 0, 1, or 2, got {dosage}")


def _counted_dosage(site, dosage: int) -> int:
    """BED codes count BIM A1. The swapped site's A1 is REF."""
    if site.reference_swapped:
        return 2 - dosage
    return dosage


def _write_bed(directory: Path, cohort) -> None:
    bytes_per = (N_SAMPLES + 3) // 4
    payload = bytearray()
    bim = []
    for site in cohort.sites:
        raw = bytearray([0xFF]) * bytes_per
        for sample, dosage in enumerate(site.dosages):
            byte_index = sample // 4
            shift = (sample % 4) * 2
            code = _bed_code(_counted_dosage(site, dosage))
            raw[byte_index] = (raw[byte_index] & ~(0x3 << shift)) | (code << shift)
        payload.extend(raw)
        counted, other = (
            (site.ref, site.alt) if site.reference_swapped else (site.alt, site.ref)
        )
        bim.append(
            f"{CHROM}\t{site.variant_id}\t0\t{site.position}\t{counted}\t{other}\n"
        )
    (directory / "cohort.bed").write_bytes(bytes((0x6C, 0x1B, 0x01)) + payload)
    (directory / "cohort.bim").write_text("".join(bim))
    fam = "".join(f"0\t{sample_id}\t0\t0\t0\t-9\n" for sample_id in cohort.sample_ids)
    (directory / "cohort.fam").write_text(fam)

    pheno = ["FID IID Y"]
    for sample_id, label in zip(cohort.sample_ids, cohort.binary):
        pheno.append(f"0 {sample_id} {label}")
    (directory / "pheno.txt").write_text("\n".join(pheno) + "\n")

    covar = ["FID IID cov"]
    for sample_id, value in zip(cohort.sample_ids, cohort.covariate):
        covar.append(f"0 {sample_id} {value:.10f}")
    (directory / "covar.txt").write_text("\n".join(covar) + "\n")

    sequence = reference_sequence(cohort)
    fasta = directory / "ref.fa"
    header = f">{CHROM}\n"
    fasta.write_text(f"{header}{sequence}\n")
    width = len(sequence)
    (directory / "ref.fa.fai").write_text(
        f"{CHROM}\t{width}\t{len(header)}\t{width}\t{width + 1}\n"
    )


def _mode_flags(mode: str) -> list[str]:
    flags = [
        "--step",
        "2",
        "--bt",
        "--firth",
        "--approx",
        "--pThresh",
        P_THRESH,
        "--ignore-pred",
        "--minMAC",
        "0.5",
    ]
    if mode == "lrt":
        flags.append("--firth-se")
    elif mode != "curvature":
        raise ValueError(f"unknown mode {mode}")
    return flags


def _run_mode(binary: Path, directory: Path, mode: str) -> list[dict[str, str]]:
    out = directory / mode
    cmd = [
        str(binary),
        *_mode_flags(mode),
        "--bed",
        str(directory / "cohort"),
        "--phenoFile",
        str(directory / "pheno.txt"),
        "--phenoCol",
        "Y",
        "--covarFile",
        str(directory / "covar.txt"),
        "--covarCol",
        "cov",
        "--bsize",
        "400",
        "--out",
        str(out),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        sys.stderr.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise RuntimeError(f"REGENIE {mode} exited {result.returncode}")
    written = list(directory.glob(f"{mode}_*.regenie"))
    if len(written) != 1:
        raise RuntimeError(f"REGENIE {mode} wrote {written}, expected one file")
    with written[0].open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter=" ")
        # Some builds separate columns with tabs. Fall back when the header
        # did not split.
        rows = list(reader)
    if rows and len(rows[0]) == 1:
        with written[0].open(newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        text = written[0].read_text()
        lines = [
            line.split()
            for line in text.splitlines()
            if line and not line.startswith("#")
        ]
        header, body = lines[0], lines[1:]
        rows = [dict(zip(header, line)) for line in body]
    return rows


def _failed(row: dict[str, str]) -> bool:
    beta = row.get("BETA", "NA")
    se = row.get("SE", "NA")
    if beta in {"NA", "nan", "NaN"} or se in {"NA", "nan", "NaN"}:
        return True
    try:
        float(beta)
        float(se)
    except ValueError:
        return True
    return False


def _number(row: dict[str, str], key: str) -> float | None:
    text = row.get(key, "NA")
    if text in {"NA", "nan", "NaN", ""}:
        return None
    return float(text)


def build_summary(binary: Path, directory: Path, cohort) -> dict:
    by_mode = {mode: _run_mode(binary, directory, mode) for mode in MODES}
    curvature = {row["ID"]: row for row in by_mode["curvature"]}
    lrt = {row["ID"]: row for row in by_mode["lrt"]}
    if set(curvature) != {site.variant_id for site in cohort.sites}:
        raise RuntimeError(
            f"curvature ids {sorted(curvature)} do not match planted ids"
        )
    variants = []
    for site in cohort.sites:
        curv = curvature[site.variant_id]
        corrected = lrt[site.variant_id]
        tested = curv.get("ALLELE1", "")
        variants.append(
            {
                "variant_id": site.variant_id,
                "ref": site.ref,
                "alt": site.alt,
                "tested_allele": tested,
                "beta": _number(corrected, "BETA"),
                "se": _number(corrected, "SE"),
                "wald_se": _number(curv, "SE"),
                "chi_square": _number(corrected, "CHISQ"),
                "log10_p": _number(corrected, "LOG10P"),
                "failed": _failed(curv) or _failed(corrected),
            }
        )
    return {
        "dosage_sha256": cohort.dosage_sha256,
        "n_samples": N_SAMPLES,
        "case_fraction": 0.04,
        "seed": cohort.seed,
        "binary_version": _version(binary),
        "variants": variants,
    }


def write_summary(path: Path, summary: dict) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT
        / "crates"
        / "empiroar-gwas"
        / "tests"
        / "fixtures"
        / "gwas_field_oracle"
        / "expected_firth_effects.json",
    )
    args = parser.parse_args()
    try:
        binary = resolve_regenie()
    except RegenieUnavailable as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    cohort = plant()
    with tempfile.TemporaryDirectory(prefix="firth_effects_") as tmp:
        directory = Path(tmp)
        _write_bed(directory, cohort)
        summary = build_summary(binary, directory, cohort)
    write_summary(args.out, summary)
    print(f"wrote {args.out} ({len(summary['variants'])} variants)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

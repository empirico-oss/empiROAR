#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy",
# ]
# ///
# expected_firth_rare_effects.json is observed output of REGENIE 4.1
# on the rare-variant planted cohort. Refresh with
# tests/gwas_field_oracle/refresh_firth_rare_effects.py.
"""Refresh the rare-variant Firth effect summary.

Resolves the external binary through ``REGENIE`` or ``REGENIE_BIN``, then
``PATH``, then common install prefixes. A missing binary exits non-zero and
names REGENIE. This script is not called from cargo test or CI.

One BED. Two REGENIE processes (curvature SE and LRT SE), not one per variant.
On alt-major sites BIM A1 is REF, which is the allele REGENIE tests. The
summary stores that tested allele so the Rust replay can restore an
ALT-oriented beta with one negation.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

from gwas_field_oracle.plant_firth_rare_cohort import (  # noqa: E402
    CHROM,
    N_SAMPLES,
    plant,
    reference_sequence,
    write_replay,
)
from gwas_field_oracle.refresh_firth_effects import (  # noqa: E402
    RegenieUnavailable,
    _version,
    resolve_regenie,
)

PREFIX_HOME = Path.home() / "Downloads" / "regenie_v4.1.gz_x86_64_OSX"


def resolve() -> Path:
    """Same lookup as the common Firth refresh, plus the local v4.1 OSX binary."""
    try:
        return resolve_regenie()
    except RegenieUnavailable:
        if PREFIX_HOME.is_file() and os.access(PREFIX_HOME, os.X_OK):
            return PREFIX_HOME
        raise


def _bed_code(dosage: int) -> int:
    if dosage == 0:
        return 0b11
    if dosage == 1:
        return 0b10
    if dosage == 2:
        return 0b00
    raise ValueError(f"dosage must be 0, 1, or 2, got {dosage}")


def _write_bed(directory: Path, cohort) -> None:
    bytes_per = (N_SAMPLES + 3) // 4
    payload = bytearray()
    bim = []
    for site in cohort.sites:
        raw = bytearray([0xFF]) * bytes_per
        for sample, dosage in enumerate(site.dosages):
            byte_index = sample // 4
            shift = (sample % 4) * 2
            # BED counts BIM A1. Alt-major sites count REF copies.
            counted = (2 - dosage) if site.alt_major else dosage
            code = _bed_code(counted)
            raw[byte_index] = (raw[byte_index] & ~(0x3 << shift)) | (code << shift)
        payload.extend(raw)
        counted_allele, other = (
            (site.ref, site.alt) if site.alt_major else (site.alt, site.ref)
        )
        bim.append(
            f"{CHROM}\t{site.variant_id}\t0\t{site.position}\t{counted_allele}\t{other}\n"
        )
    (directory / "cohort.bed").write_bytes(bytes((0x6C, 0x1B, 0x01)) + payload)
    (directory / "cohort.bim").write_text("".join(bim))
    fam = "".join(f"0\t{sample_id}\t0\t0\t0\t-9\n" for sample_id in cohort.sample_ids)
    (directory / "cohort.fam").write_text(fam)

    pheno = ["FID IID Y"]
    for sample_id, label in zip(cohort.sample_ids, cohort.binary):
        pheno.append(f"0 {sample_id} {label}")
    (directory / "pheno.txt").write_text("\n".join(pheno) + "\n")

    covar = ["FID IID cov1 cov2"]
    for sample_id, left, right in zip(cohort.sample_ids, cohort.cov1, cohort.cov2):
        covar.append(f"0 {sample_id} {left:.10f} {right:.10f}")
    (directory / "covar.txt").write_text("\n".join(covar) + "\n")

    sequence = reference_sequence(cohort)
    header = f">{CHROM}\n"
    (directory / "ref.fa").write_text(f"{header}{sequence}\n")
    width = len(sequence)
    (directory / "ref.fa.fai").write_text(
        f"{CHROM}\t{width}\t{len(header)}\t{width}\t{width + 1}\n"
    )


def _number(row: dict[str, str], key: str) -> float | None:
    text = row.get(key, "NA")
    if text in {"NA", "nan", "NaN", ""}:
        return None
    return float(text)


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


def build_summary(binary: Path, directory: Path, cohort) -> dict:
    by_mode = {mode: _run(binary, directory, mode) for mode in ("curvature", "lrt")}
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
        if tested != site.counted_allele:
            raise RuntimeError(
                f"{site.variant_id} REGENIE tested {tested}, planted A1 {site.counted_allele}"
            )
        variants.append(
            {
                "variant_id": site.variant_id,
                "ref": site.ref,
                "alt": site.alt,
                "tested_allele": tested,
                "alt_major": site.alt_major,
                "rare_mac": site.rare_mac,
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
        "n_cases": 80,
        "seed": cohort.seed,
        "binary_version": _version(binary),
        "sparse_mac_threshold": 50,
        "variants": variants,
    }


def _run(binary: Path, directory: Path, mode: str) -> list[dict[str, str]]:
    """REGENIE step 2 on this cohort. Mirrors refresh_firth_effects._run_mode
    except the covariate columns are cov1 and cov2."""
    import subprocess

    flags = [
        "--step",
        "2",
        "--bt",
        "--firth",
        "--approx",
        "--pThresh",
        "0.999999",
        "--ignore-pred",
        "--minMAC",
        "1",
    ]
    if mode == "lrt":
        flags.append("--firth-se")
    out = directory / mode
    cmd = [
        str(binary),
        *flags,
        "--bed",
        str(directory / "cohort"),
        "--phenoFile",
        str(directory / "pheno.txt"),
        "--phenoCol",
        "Y",
        "--covarFile",
        str(directory / "covar.txt"),
        "--covarCol",
        "cov1,cov2",
        "--bsize",
        "400",
        "--threads",
        "1",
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
    text = written[0].read_text()
    lines = [
        line.split() for line in text.splitlines() if line and not line.startswith("#")
    ]
    header, body = lines[0], lines[1:]
    rows = [dict(zip(header, line)) for line in body]
    if not rows:
        raise RuntimeError(f"REGENIE {mode} wrote no rows")
    return rows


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
        / "expected_firth_rare_effects.json",
    )
    parser.add_argument(
        "--planted",
        type=Path,
        default=ROOT
        / "crates"
        / "empiroar-gwas"
        / "tests"
        / "fixtures"
        / "gwas_field_oracle",
    )
    args = parser.parse_args()
    try:
        binary = resolve()
    except RegenieUnavailable as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    cohort = plant()
    write_replay(args.planted, cohort)
    import tempfile

    with tempfile.TemporaryDirectory(prefix="firth_rare_") as tmp:
        directory = Path(tmp)
        _write_bed(directory, cohort)
        summary = build_summary(binary, directory, cohort)
    import json

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out} ({len(summary['variants'])} variants, {_version(binary)})")
    print(f"wrote {args.planted / 'planted_firth_rare_cohort.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

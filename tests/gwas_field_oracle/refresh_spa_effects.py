#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Refresh the rare-variant SPA effect summary.

Provenance: observed output of REGENIE 4.1 on the planted cohorts below,
including the six ``swapped_pos_maf05_r*`` rows. Those rows are compared to
REGENIE's SPA beta: the ALT-major fast path agrees with REGENIE once SPA is
solved on the cohort minor allele, so a refresh writes REGENIE for every row. The binary is resolved through
``REGENIE_BIN``, then ``regenie`` on ``PATH``, then ``/usr/local/bin/regenie``.
A missing binary is a non-zero exit. This script is not called from
``cargo test``.

Writes statistics per variant, not the dosage matrix. The dosage hash is
SHA-256 of the planted hard calls (sample-major, site-major, missing as
255). It does not include a tool name.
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

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "crates" / "empiroar-gwas" / "tests" / "fixtures" / "gwas_field_oracle"
EXPECTED = FIXTURE / "expected_spa_effects.json"

N = 2_000
CHROM = "1"
COVAR_NAME = "c1"
# Production default. MAC 5 and MAF 0.01 at 4% cases still put a cell
# under this and route to Fisher. v1 uses MAF 0.05 as the rare axis.
MIN_CELL = 25
# One process per (cohort, mode). Not per variant.
MODES = ("score", "spa")


class ExternalBinaryUnavailable(RuntimeError):
    """The association binary could not be resolved."""


def resolve_binary() -> Path:
    configured = os.environ.get("REGENIE_BIN")
    if configured:
        path = Path(configured)
        if path.is_file() and os.access(path, os.X_OK):
            return path
        raise ExternalBinaryUnavailable(f"REGENIE_BIN={configured} is not an executable")
    found = shutil.which("regenie")
    if found:
        return Path(found)
    mac = Path("/usr/local/bin/regenie")
    if mac.is_file() and os.access(mac, os.X_OK):
        return mac
    raise ExternalBinaryUnavailable(
        "association binary was not found (REGENIE_BIN unset, regenie not on PATH, "
        "/usr/local/bin/regenie absent)"
    )


def _bed_code(dosage: int) -> int:
    if dosage < 0:
        return 0b01
    if dosage == 0:
        return 0b11
    if dosage == 1:
        return 0b10
    if dosage == 2:
        return 0b00
    raise ValueError(f"dosage {dosage} is not 0, 1, 2, or missing")


def write_bed(prefix: Path, dosages: np.ndarray) -> None:
    """dosages: (n_variants, n_samples) int8, -1 missing."""
    n_variants, n_samples = dosages.shape
    bytes_per = (n_samples + 3) // 4
    payload = bytearray(n_variants * bytes_per)
    for variant in range(n_variants):
        base = variant * bytes_per
        row = dosages[variant]
        for sample in range(n_samples):
            code = _bed_code(int(row[sample]))
            byte_index = base + sample // 4
            shift = (sample % 4) * 2
            payload[byte_index] = (payload[byte_index] & ~(0x3 << shift)) | (code << shift)
    prefix.with_suffix(".bed").write_bytes(bytes([0x6C, 0x1B, 0x01]) + payload)


def export_planted_cohorts(path: Path) -> None:
    """Write the dosages, phenotype, and covariate the Rust test replays.

    ``cargo test`` reads this file. It does not call this script and does
    not need numpy. A refresh that changes the seed must rewrite it.
    """
    cohorts = []
    for case_fraction, seed in ((0.04, 840), (0.50, 841)):
        cohort = plant_cohort(case_fraction, seed)
        cohorts.append(
            {
                "case_fraction": case_fraction,
                "seed": seed,
                "dosage_hash": dosage_hash(cohort["dosages"]),
                "sample_ids": cohort["sample_ids"],
                "phenotype": [int(v) for v in cohort["phenotype"]],
                "covariate": [float(v) for v in cohort["covariate"]],
                "dosages": cohort["dosages"].astype(int).tolist(),
                "sites": [
                    {
                        "variant_id": site["variant_id"],
                        "position": site["position"],
                        "ref": site["ref"],
                        "alt": site["alt"],
                        "bim_a1": site["bim_a1"],
                        "bim_a2": site["bim_a2"],
                        "bim_id": site["bim_id"],
                        "role": site["role"],
                    }
                    for site in cohort["sites"]
                ],
            }
        )
    path.write_text(json.dumps({"cohorts": cohorts}) + "\n")


def dosage_hash(dosages: np.ndarray) -> str:
    """SHA-256 of sample-major hard calls. Missing is 255. No tool name."""
    coded = np.where(dosages < 0, np.uint8(255), dosages.astype(np.uint8))
    return hashlib.sha256(np.ascontiguousarray(coded).tobytes()).hexdigest()


def _carriers(rng: np.random.Generator, n: int, mac: int) -> np.ndarray:
    """Place ``mac`` heterozygotes. Returns ALT counts in {0, 1}."""
    dosage = np.zeros(n, dtype=np.int8)
    picks = rng.choice(n, size=mac, replace=False)
    dosage[picks] = 1
    return dosage


def _maf_row(rng: np.random.Generator, n: int, maf: float) -> np.ndarray:
    """Hard-call dosages from a binomial allele frequency. No missingness."""
    alleles = rng.random((n, 2)) < maf
    return alleles.sum(axis=1).astype(np.int8)


def plant_cohort(case_fraction: float, seed: int) -> dict:
    """One cohort: N=2000, one weak covariate, a few dozen variants.

    Case fraction 0.04 and 0.50 are the v1 axes. Effects are null, +1.6,
    and -1.2 on the log-OR scale, planted by shifting case probability with
    dosage before the case labels are drawn. One site is reference-swapped
    (BIM A1 is REF) so the reader must sign-adjust.
    """
    rng = np.random.default_rng(seed)
    covariate = rng.normal(0.0, 1.0, size=N).astype(np.float64)
    # Weak covariate: a small shift, not a case-correlated design.
    logit = -np.log((1.0 - case_fraction) / case_fraction) + 0.15 * covariate

    specs: list[dict] = []
    # (role, af mode, effect, swapped)
    grid = [
        ("null_maf05", "maf05", 0.0, False),
        ("null_maf25", "maf25", 0.0, False),
        ("pos_maf05", "maf05", 1.6, False),
        ("pos_maf25", "maf25", 1.6, False),
        ("neg_maf05", "maf05", -0.4, False),
        ("neg_maf25", "maf25", -1.2, False),
        ("swapped_pos_maf05", "maf05", 1.6, True),
    ]
    # Three replicates of the grid so the null lambda has a few dozen sites.
    dosages = []
    for replicate in range(3):
        for role, af, effect, swapped in grid:
            if af == "mac5":
                row = _carriers(rng, N, 5)
            elif af == "maf05":
                row = _maf_row(rng, N, 0.05)
            else:
                row = _maf_row(rng, N, 0.25)
            dosages.append(row)
            specs.append(
                {
                    "role": f"{role}_r{replicate}",
                    "effect": effect,
                    "swapped": swapped,
                    "af": af,
                }
            )
    dosage_matrix = np.vstack(dosages)
    # Each site's planted log-OR shifts the case probability. Null sites
    # contribute nothing, so the rare and common effects are both in the
    # phenotype the association binary sees.
    shift = np.zeros(N, dtype=np.float64)
    for row, spec in zip(dosage_matrix, specs, strict=True):
        if spec["effect"] == 0.0:
            continue
        centered = row.astype(np.float64)
        centered -= centered.mean()
        shift += spec["effect"] * centered
    case_prob = 1.0 / (1.0 + np.exp(-(logit + shift)))
    phenotype = (rng.random(N) < case_prob).astype(np.int8)

    sites = []
    for index, spec in enumerate(specs):
        position = 1000 + index
        ref, alt = ("A", "G")
        # Swapped: BIM counted allele is REF, so the external ALLELE1 is REF.
        bim_a1, bim_a2 = (ref, alt) if spec["swapped"] else (alt, ref)
        variant_id = f"chr{CHROM}:{position}:{ref}:{alt}"
        sites.append(
            {
                **spec,
                "variant_id": variant_id,
                "position": position,
                "ref": ref,
                "alt": alt,
                "bim_a1": bim_a1,
                "bim_a2": bim_a2,
                "bim_id": f"{CHROM}:{position}:{bim_a1}:{bim_a2}",
            }
        )
    return {
        "case_fraction": case_fraction,
        "seed": seed,
        "sample_ids": [f"s{i:04d}" for i in range(N)],
        "phenotype": phenotype,
        "covariate": covariate,
        "dosages": dosage_matrix,
        "sites": sites,
    }


def write_inputs(work: Path, cohort: dict) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    prefix = work / "geno"
    write_bed(prefix, cohort["dosages"])
    bim = []
    for site in cohort["sites"]:
        bim.append(
            f"{CHROM}\t{site['bim_id']}\t0\t{site['position']}\t{site['bim_a1']}\t{site['bim_a2']}"
        )
    prefix.with_suffix(".bim").write_text("\n".join(bim) + "\n")
    fam = [f"0\t{sample_id}\t0\t0\t0\t-9" for sample_id in cohort["sample_ids"]]
    prefix.with_suffix(".fam").write_text("\n".join(fam) + "\n")
    pheno_lines = ["FID IID bt"]
    covar_lines = [f"FID IID {COVAR_NAME}"]
    for sample_id, case, cov in zip(
        cohort["sample_ids"], cohort["phenotype"], cohort["covariate"], strict=True
    ):
        pheno_lines.append(f"0 {sample_id} {int(case)}")
        covar_lines.append(f"0 {sample_id} {cov:.8f}")
    (work / "pheno.txt").write_text("\n".join(pheno_lines) + "\n")
    (work / "covar.txt").write_text("\n".join(covar_lines) + "\n")
    return prefix


def _flags(mode: str) -> list[str]:
    if mode == "score":
        return ["--bt", "--ignore-pred"]
    if mode == "spa":
        return ["--bt", "--spa", "--pThresh", "0.05", "--ignore-pred"]
    raise ValueError(mode)


def run_mode(binary: Path, prefix: Path, work: Path, mode: str) -> dict[str, dict[str, str]]:
    out = work / mode
    cmd = [
        str(binary),
        "--step",
        "2",
        "--bed",
        str(prefix),
        "--phenoFile",
        str(work / "pheno.txt"),
        "--phenoCol",
        "bt",
        "--covarFile",
        str(work / "covar.txt"),
        "--covarCol",
        COVAR_NAME,
        *_flags(mode),
        "--bsize",
        "100",
        "--minMAC",
        "0.5",
        "--threads",
        "1",
        "--out",
        str(out),
    ]
    completed = subprocess.run(cmd, cwd=work, check=False, text=True, capture_output=True)
    if completed.returncode != 0:
        tail = (completed.stderr or completed.stdout)[-2000:]
        raise RuntimeError(f"{mode} failed ({completed.returncode}): {tail}")
    matches = sorted(work.glob(f"{mode}_bt.regenie"))
    if len(matches) != 1:
        raise RuntimeError(f"{mode}: expected one association output, found {matches}")
    text = matches[0].read_text().strip().splitlines()
    header = text[0].split()
    rows = {}
    for line in text[1:]:
        fields = line.split()
        row = dict(zip(header, fields, strict=True))
        rows[row["ID"]] = row
    return rows


def _number(text: str | None) -> float | None:
    if text is None or text in {"NA", "nan", ""}:
        return None
    return float(text)


def summarize(cohort: dict, spa_rows: dict[str, dict[str, str]], score_rows: dict[str, dict[str, str]]) -> list[dict]:
    summary = []
    for site in cohort["sites"]:
        spa = spa_rows.get(site["bim_id"])
        score = score_rows.get(site["bim_id"])
        failed = spa is None or _number(spa.get("LOG10P")) is None or _number(spa.get("CHISQ")) is None
        tested = None if spa is None else spa.get("ALLELE1")
        summary.append(
            {
                "variant_id": site["variant_id"],
                "ref": site["ref"],
                "alt": site["alt"],
                "tested_allele": tested,
                "beta": None if failed else _number(spa.get("BETA")),
                "se": None if failed else _number(spa.get("SE")),
                "chi_square": None if failed else _number(spa.get("CHISQ")),
                "log10_p": None if failed else _number(spa.get("LOG10P")),
                "score_beta": None if score is None else _number(score.get("BETA")),
                "failed": failed,
                "role": site["role"],
                "case_fraction": cohort["case_fraction"],
            }
        )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=None)
    args = parser.parse_args()
    try:
        binary = resolve_binary()
    except ExternalBinaryUnavailable as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    work = args.work or Path("/tmp/spa-effects-refresh")
    cohorts = [
        plant_cohort(0.04, seed=840),
        plant_cohort(0.50, seed=841),
    ]
    documents = []
    for cohort in cohorts:
        tag = f"cf{int(cohort['case_fraction'] * 100):02d}"
        cohort_dir = work / tag
        prefix = write_inputs(cohort_dir, cohort)
        print(f"{tag}: running association binary on {prefix.name}", file=sys.stderr)
        spa_rows = run_mode(binary, prefix, cohort_dir, "spa")
        score_rows = run_mode(binary, prefix, cohort_dir, "score")
        documents.append(
            {
                "case_fraction": cohort["case_fraction"],
                "n": N,
                "seed": cohort["seed"],
                "dosage_hash": dosage_hash(cohort["dosages"]),
                "sites": summarize(cohort, spa_rows, score_rows),
            }
        )
    payload = {
        "contract": {
            "n": N,
            "min_cell_count_threshold": MIN_CELL,
            "source": "expected",
            "binary": "REGENIE 4.1",
            "refresh": "tests/gwas_field_oracle/refresh_spa_effects.py",
        },
        "cohorts": documents,
    }
    EXPECTED.write_text(json.dumps(payload) + "\n")
    planted = FIXTURE / "planted_spa_cohorts.json"
    export_planted_cohorts(planted)
    print(f"wrote {EXPECTED}")
    print(f"wrote {planted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

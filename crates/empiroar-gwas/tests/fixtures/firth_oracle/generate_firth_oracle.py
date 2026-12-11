#!/usr/bin/env python3
# /// script
# dependencies = [
#   "numpy",
# ]
# ///
"""
One-off generator: synthetic data + REGENIE approximate Firth -> JSON oracle fixture.

For each fixture (significant +, significant -, null, rare moderate,
no-covariates significant):
  1. Generate deterministic synthetic genotypes / phenotypes / covariates
  2. Write PLINK BED + REGENIE phenotype/covariate files into a temp work dir
  3. Invoke REGENIE step 2 with approximate Firth (`--firth --approx`),
     `--ignore-pred` (skip step-1 LOCO), and `--pThresh 0.999999`
     (REGENIE rejects 1.0; this ceiling still forces Firth on every variant)
  4. Parse the .regenie output and capture (BETA, SE, CHISQ, LOG10P)

`--approx` is the profile-likelihood Firth the solver computes. Plain
`--firth` without `--approx` is joint exact Firth and is not what this
fixture records. Do not drop `--approx`.

Emit a self-contained JSON fixture (input arrays + expected stats) consumed
by the Firth oracle tests under crates/empiroar-gwas/tests/.

Re-run only when the fixture set changes:
  uv run --script crates/empiroar-gwas/tests/fixtures/firth_oracle/generate_firth_oracle.py \
    --regenie-bin tests/end_to_end_tests/external_bins/regenie_v4.1.gz_x86_64_OSX \
    --out-json   crates/empiroar-gwas/tests/fixtures/firth_oracle/firth_oracle.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# PLINK1 BED variant-major encoding:
#   00 -> homozygous A1 (first allele in .bim) = 2 alt alleles when A1=alt
#   01 -> missing
#   10 -> heterozygous
#   11 -> homozygous A2 = 0 alt alleles when A2=ref
# We always write A1=A (alt), A2=T (ref) and store dosages 0/1/2 as alt counts.
_BED_CODE = {0: 0b11, 1: 0b10, 2: 0b00}


def write_bed(prefix: Path, genotypes: np.ndarray, sample_ids: list[str], variant_id: str) -> None:
    n = len(genotypes)
    if genotypes.shape != (n,):
        raise ValueError(f"expected 1-D genotypes, got shape {genotypes.shape}")

    bed_path = prefix.with_suffix(".bed")
    with bed_path.open("wb") as f:
        f.write(bytes([0x6c, 0x1b, 0x01]))
        byte = 0
        bit = 0
        for s in range(n):
            g = int(genotypes[s])
            if g not in _BED_CODE:
                raise ValueError(f"genotype must be 0/1/2, got {g} at sample {s}")
            byte |= _BED_CODE[g] << bit
            bit += 2
            if bit == 8:
                f.write(bytes([byte]))
                byte = 0
                bit = 0
        if bit > 0:
            f.write(bytes([byte]))

    bim_path = prefix.with_suffix(".bim")
    bim_path.write_text(f"1\t{variant_id}\t0\t1\tA\tT\n")

    fam_path = prefix.with_suffix(".fam")
    fam_lines = [f"{sid}\t{sid}\t0\t0\t0\t-9" for sid in sample_ids]
    fam_path.write_text("\n".join(fam_lines) + "\n")


@dataclass
class FixtureSpec:
    name: str
    n_samples: int
    seed: int
    true_beta: float
    maf: float
    n_covariates: int  # 0, 1, or 2
    description: str


SPECS: list[FixtureSpec] = [
    FixtureSpec(
        name="significant_positive",
        n_samples=500,
        seed=11,
        true_beta=0.8,
        maf=0.30,
        n_covariates=2,
        description="Common variant, large positive effect, age+sex covariates",
    ),
    FixtureSpec(
        name="significant_protective",
        n_samples=500,
        seed=13,
        true_beta=-0.7,
        maf=0.30,
        n_covariates=2,
        description="Common variant, protective effect, age+sex covariates",
    ),
    FixtureSpec(
        name="null_variant",
        n_samples=500,
        seed=17,
        true_beta=0.0,
        maf=0.30,
        n_covariates=2,
        description="Common variant, no real signal, age+sex covariates",
    ),
    FixtureSpec(
        name="rare_moderate",
        n_samples=500,
        seed=19,
        true_beta=1.0,
        maf=0.05,
        n_covariates=2,
        description="Rare variant, moderate effect, age+sex covariates",
    ),
    FixtureSpec(
        name="no_covariates_significant",
        n_samples=500,
        seed=23,
        true_beta=0.6,
        maf=0.30,
        n_covariates=0,
        description="Common variant, intercept-only null",
    ),
    FixtureSpec(
        name="rare_low_mac_multicov",
        n_samples=1000,
        seed=29,
        true_beta=0.7,
        maf=0.02,
        n_covariates=2,
        description="Low-MAC variant (MAC < 50) with age+sex covariates; exercises the sparse Firth carrier path",
    ),
]


def simulate(spec: FixtureSpec):
    rng = np.random.default_rng(spec.seed)

    g = rng.binomial(2, spec.maf, size=spec.n_samples).astype(np.int32)

    cov_arrays: dict[str, np.ndarray] = {}
    if spec.n_covariates >= 1:
        cov_arrays["age"] = rng.uniform(0.0, 1.0, size=spec.n_samples)
    if spec.n_covariates >= 2:
        cov_arrays["sex"] = rng.integers(0, 2, size=spec.n_samples).astype(np.float64)

    intercept = -0.5
    eta = np.full(spec.n_samples, intercept) + spec.true_beta * g
    if "age" in cov_arrays:
        eta += 0.6 * cov_arrays["age"]
    if "sex" in cov_arrays:
        eta += 0.3 * cov_arrays["sex"]

    p = 1.0 / (1.0 + np.exp(-eta))
    y = (rng.uniform(0.0, 1.0, size=spec.n_samples) < p).astype(np.int32)

    return g, y, cov_arrays


def write_pheno_file(path: Path, sample_ids: list[str], y: np.ndarray) -> None:
    # REGENIE BT default encoding: 0=control, 1=case, NA=missing.
    # (`-1` / `--cc12` switches to 1/2 encoding, which we do NOT use.)
    lines = ["FID\tIID\tY"]
    for sid, yi in zip(sample_ids, y):
        lines.append(f"{sid}\t{sid}\t{int(yi)}")
    path.write_text("\n".join(lines) + "\n")


def write_cov_file(path: Path, sample_ids: list[str], cov_arrays: dict[str, np.ndarray]) -> bool:
    if not cov_arrays:
        return False
    cov_names = sorted(cov_arrays.keys())
    header = ["FID", "IID"] + cov_names
    lines = ["\t".join(header)]
    for i, sid in enumerate(sample_ids):
        row = [sid, sid] + [f"{cov_arrays[name][i]:.10f}" for name in cov_names]
        lines.append("\t".join(row))
    path.write_text("\n".join(lines) + "\n")
    return True


def assert_firth_applied(log_path: Path) -> None:
    """REGENIE's TEST column is `ADD` regardless of whether Firth ran (it
    denotes the additive model, not the test type). The log file is the
    authoritative source: confirm Firth was applied to the variant and the
    fit didn't fail / get skipped."""
    if not log_path.exists():
        raise RuntimeError(f"REGENIE log not found: {log_path}")
    log = log_path.read_text()
    if "Number of tests with Firth correction : 1" not in log:
        raise RuntimeError(
            f"Firth was NOT applied to the variant. Log:\n{log}"
        )
    if "Number of failed tests : (0/1)" not in log:
        raise RuntimeError(
            f"Firth fit failed for the variant. Log:\n{log}"
        )
    if "Number of ignored tests due to low MAC : 0" not in log:
        raise RuntimeError(
            f"Variant was ignored due to low MAC. Log:\n{log}"
        )


def run_regenie(regenie_bin: Path, work_dir: Path, has_cov: bool) -> Path:
    cmd = [
        str(regenie_bin),
        "--step", "2",
        "--bed", str(work_dir / "geno"),
        "--phenoFile", str(work_dir / "pheno.txt"),
        "--phenoCol", "Y",
        "--bt",
        "--firth",
        # `--approx` selects REGENIE's approximate (profile-likelihood)
        # Firth: SNP effect is estimated conditional on the null model
        # parameters, identical in spirit to our compact-carrier Newton on
        # `eta = offset + beta * g`. Plain `--firth` (without `--approx`)
        # would invoke joint exact Firth on the full design and produce a
        # different beta -- not what our solver computes.
        "--approx",
        # REGENIE rejects pThresh == 1.0; use a value strictly inside (0,1)
        # large enough that no fixture's score-test p exceeds it (so Firth
        # is always applied).
        "--pThresh", "0.999999",
        "--ignore-pred",
        "--bsize", "100",
        "--minMAC", "0.5",
        "--out", str(work_dir / "out"),
    ]
    if has_cov:
        cmd += ["--covarFile", str(work_dir / "covar.txt")]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.stderr.write(f"REGENIE failed (returncode={result.returncode}):\n")
        sys.stderr.write(f"--- stdout ---\n{result.stdout}\n")
        sys.stderr.write(f"--- stderr ---\n{result.stderr}\n")
        log_path = work_dir / "out.log"
        if log_path.exists():
            sys.stderr.write(f"--- {log_path} ---\n{log_path.read_text()}\n")
        sys.exit(1)
    assert_firth_applied(work_dir / "out.log")
    return work_dir / "out_Y.regenie"


def parse_regenie_output(path: Path) -> dict:
    if not path.exists():
        raise RuntimeError(f"REGENIE output not found: {path}")

    text = path.read_text().strip()
    lines = text.split("\n")
    if len(lines) < 2:
        raise RuntimeError(f"REGENIE output unexpectedly short:\n{text}")

    header = lines[0].split()
    rows = [line.split() for line in lines[1:]]
    # Skip any header-style or comment-prefixed lines (REGENIE sometimes emits them)
    rows = [r for r in rows if r and not r[0].startswith("#")]
    if len(rows) != 1:
        raise RuntimeError(
            f"Expected 1 variant row in REGENIE output, got {len(rows)}.\n"
            f"Header: {header}\n"
            f"Rows: {rows}"
        )

    record = dict(zip(header, rows[0]))
    return {
        "test": record.get("TEST", ""),
        "n": int(record["N"]),
        "beta": float(record["BETA"]),
        "se": float(record["SE"]),
        "chisq": float(record["CHISQ"]),
        "log10p": float(record["LOG10P"]),
    }


def generate_fixture(spec: FixtureSpec, regenie_bin: Path, work_root: Path) -> dict:
    work_dir = work_root / spec.name
    work_dir.mkdir(parents=True, exist_ok=True)

    g, y, cov_arrays = simulate(spec)
    sample_ids = [f"S{i:05d}" for i in range(spec.n_samples)]

    write_bed(work_dir / "geno", g, sample_ids, "rs_test")
    write_pheno_file(work_dir / "pheno.txt", sample_ids, y)
    has_cov = write_cov_file(work_dir / "covar.txt", sample_ids, cov_arrays)

    output_path = run_regenie(regenie_bin, work_dir, has_cov)
    expected = parse_regenie_output(output_path)

    cov_names = sorted(cov_arrays.keys())
    return {
        "name": spec.name,
        "description": spec.description,
        "n_samples": spec.n_samples,
        "seed": spec.seed,
        "true_beta": spec.true_beta,
        "maf": spec.maf,
        "genotype": g.tolist(),
        "phenotype": y.tolist(),
        "covariate_names": cov_names,
        "covariates": (
            [
                [float(cov_arrays[name][i]) for name in cov_names]
                for i in range(spec.n_samples)
            ]
            if cov_arrays
            else []
        ),
        "expected": expected,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regenie-bin", required=True, type=Path)
    ap.add_argument("--out-json", required=True, type=Path)
    ap.add_argument(
        "--keep-work-dir",
        action="store_true",
        help="Keep the temporary REGENIE work directory for inspection",
    )
    ap.add_argument(
        "--only",
        action="append",
        default=None,
        help="Generate only the named fixture(s); may be passed multiple times. "
        "When set, the output JSON contains just those fixtures (merge externally).",
    )
    args = ap.parse_args()

    if not args.regenie_bin.exists() or not args.regenie_bin.is_file():
        sys.exit(f"REGENIE binary not found: {args.regenie_bin}")

    work_root = Path(tempfile.mkdtemp(prefix="firth_oracle_"))
    sys.stderr.write(f"Work dir: {work_root}\n")

    specs = SPECS
    if args.only:
        wanted = set(args.only)
        specs = [s for s in SPECS if s.name in wanted]
        missing = wanted - {s.name for s in specs}
        if missing:
            sys.exit(f"Unknown fixture name(s): {sorted(missing)}")

    fixtures: list[dict] = []
    for spec in specs:
        sys.stderr.write(f"Generating fixture: {spec.name}\n")
        fixtures.append(generate_fixture(spec, args.regenie_bin, work_root))

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("w") as f:
        json.dump(
            {
                "regenie_version": args.regenie_bin.name,
                "regenie_flags": "--firth --approx --pThresh 0.999999 --ignore-pred --bt",
                "fixtures": fixtures,
            },
            f,
            indent=2,
        )
    sys.stderr.write(f"Wrote {len(fixtures)} fixtures to {args.out_json}\n")

    if not args.keep_work_dir:
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    main()

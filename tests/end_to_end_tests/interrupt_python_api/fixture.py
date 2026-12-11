"""Synthetic PLINK -> roar GWAS fixture sized to be interruptible.

The unit tests for the cancellation primitive and the PyO3 wrapper are fast and
deterministic; this fixture exists so the *end-to-end* test can interrupt a real
``run_gwas`` after native output writing starts. That requires an
input large enough that the run takes appreciably longer than the ~50 ms signal
poll cadence, but small enough to build in a second or two.
"""

from __future__ import annotations

import pathlib
import random

import pyarrow as pa
import pyarrow.parquet as pq

from empiroar.core import ConvertConfig, GwasConfig, run_convert

PLINK_BED_MAGIC = bytes([0x6C, 0x1B, 0x01])

# Genome shape. ~40k variants x 400 samples keeps the BED small (a few MB) while
# giving the streaming GWAS enough blocks that a mid-run SIGINT reliably lands
# before completion on CI-class hardware.
NUM_SAMPLES = 400
VARIANTS_PER_CHROM = 20_000
CHROMS = ("1", "2")

# PLINK 2-bit codes (little-endian within each byte, 4 samples per byte).
# 0b00 hom-A1, 0b01 missing, 0b10 het, 0b11 hom-A2. Missing is avoided here so
# every variant is analyzable; the point is loop length, not edge cases.
_HOM_A1 = 0b00
_HET = 0b10
_HOM_A2 = 0b11


def _sample_ids() -> list[str]:
    return [f"IND{i:04d}" for i in range(NUM_SAMPLES)]


def _pack_variant(codes: list[int]) -> bytes:
    """Pack per-sample 2-bit codes into PLINK SNP-major bytes (4 samples/byte)."""
    out = bytearray()
    for base in range(0, len(codes), 4):
        byte = 0
        for offset in range(4):
            idx = base + offset
            code = codes[idx] if idx < len(codes) else _HOM_A1
            byte |= code << (offset * 2)
        out.append(byte)
    return bytes(out)


def write_synthetic_plink(
    prefix: pathlib.Path, seed: int = 1234
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Write a synthetic bed/bim/fam triplet under ``prefix``.*."""
    prefix.parent.mkdir(parents=True, exist_ok=True)
    bed_path = prefix.with_suffix(".bed")
    bim_path = prefix.with_suffix(".bim")
    fam_path = prefix.with_suffix(".fam")

    rng = random.Random(seed)

    bim_lines: list[str] = []
    bed = bytearray(PLINK_BED_MAGIC)
    for chrom in CHROMS:
        for i in range(VARIANTS_PER_CHROM):
            pos = 1000 + i
            bim_lines.append(f"{chrom}\tchr{chrom}:{pos}:A:T\t0\t{pos}\tA\tT")
            codes = [
                rng.choices((_HOM_A1, _HET, _HOM_A2), weights=(60, 30, 10))[0]
                for _ in range(NUM_SAMPLES)
            ]
            bed.extend(_pack_variant(codes))
    bim_path.write_text("\n".join(bim_lines) + "\n")

    fam_lines = [
        f"FAM{i}\t{sid}\t0\t0\t{(i % 2) + 1}\t-9" for i, sid in enumerate(_sample_ids())
    ]
    fam_path.write_text("\n".join(fam_lines) + "\n")

    bed_path.write_bytes(bytes(bed))
    return bed_path, bim_path, fam_path


def write_phenotype(path: pathlib.Path, seed: int = 99) -> pathlib.Path:
    rng = random.Random(seed)
    ids = _sample_ids()
    table = pa.table(
        {
            "eid": ids,
            "trait1": [rng.randint(0, 1) for _ in ids],
        }
    )
    path.mkdir(parents=True, exist_ok=True)
    out = path / "phenotypes.parquet"
    pq.write_table(table, out)
    return out


def write_covariates(path: pathlib.Path, seed: int = 7) -> pathlib.Path:
    rng = random.Random(seed)
    ids = _sample_ids()
    table = pa.table(
        {
            "eid": ids,
            "Sex": [i % 2 for i in range(len(ids))],
            "PC1": [rng.gauss(0, 1) for _ in ids],
            "PC2": [rng.gauss(0, 1) for _ in ids],
            "EstimatedAge": [float(30 + (i % 40)) for i in range(len(ids))],
        }
    )
    path.mkdir(parents=True, exist_ok=True)
    out = path / "covariates.parquet"
    pq.write_table(table, out)
    return out


def build_gwas_config(root: pathlib.Path) -> GwasConfig:
    """Build (and materialize the roar dataset for) a runnable GWAS config.

    A small ``block_size`` keeps the streaming block loop's cancellation
    checkpoint firing frequently so a mid-run SIGINT is observed promptly.
    """
    roar_out = build_roar_dataset(root)
    pheno_dir = root / "phenotypes"
    covar_dir = root / "covariates"

    write_phenotype(pheno_dir)
    write_covariates(covar_dir)

    return GwasConfig(
        str(roar_out),
        str(pheno_dir),
        str(root / "gwas_out"),
        covariate_data=str(covar_dir),
        phenotypes=["trait1"],
        threads=1,
        block_size=500,
        sample_id_column="eid",
        write_mode="overwrite",
        working_dir=str(root / "gwas_staging"),
        fet_min_cell_count=1,
    )


def build_roar_dataset(root: pathlib.Path) -> pathlib.Path:
    """Build the shared local roar input used by interrupt architecture cases."""
    plink_prefix = root / "plink"
    roar_out = root / "genetic.roar"
    bed, bim, fam = write_synthetic_plink(plink_prefix)
    run_convert(
        ConvertConfig(
            f"{roar_out}/",
            bed=str(bed),
            bim=str(bim),
            fam=str(fam),
            threads=1,
            write_mode="overwrite",
            rows_per_batch=2000,
            batches_per_file=4,
        )
    )
    return roar_out

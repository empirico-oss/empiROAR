"""Minimal GWAS input fixture (plink → convert → roar) for skeleton runs."""

from __future__ import annotations

import pathlib

import pyarrow as pa
import pyarrow.parquet as pq

from empiroar.core import ConvertConfig, GwasConfig


def write_minimal_plink(
    prefix: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    bed_path = prefix.with_suffix(".bed")
    bim_path = prefix.with_suffix(".bim")
    fam_path = prefix.with_suffix(".fam")

    bim_lines = [
        "1\tchr1:1000:A:T\t0\t1000\tA\tT",
        "1\tchr1:1100:A:T\t0\t1100\tA\tT",
        "1\tchr1:1200:A:T\t0\t1200\tA\tT",
        "2\tchr2:2000:A:T\t0\t2000\tA\tT",
        "2\tchr2:2100:A:T\t0\t2100\tA\tT",
    ]
    bim_path.write_text("\n".join(bim_lines) + "\n")

    fam_lines = [
        "FAM1\tIND1\t0\t0\t1\t-9",
        "FAM1\tIND2\t0\t0\t2\t-9",
        "FAM2\tIND3\t0\t0\t1\t-9",
        "FAM2\tIND4\t0\t0\t2\t-9",
    ]
    fam_path.write_text("\n".join(fam_lines) + "\n")

    genotype_bytes = bytes(
        [
            0x6C,
            0x1B,
            0x01,
            0b00_01_10_11,
            0b00_00_00_00,
            0b01_01_01_01,
            0b10_10_10_10,
            0b11_11_11_11,
        ]
    )
    bed_path.write_bytes(genotype_bytes)
    return bed_path, bim_path, fam_path


def _sample_ids() -> list[str]:
    return ["IND1", "IND2", "IND3", "IND4"]


def write_minimal_phenotype(path: pathlib.Path) -> pathlib.Path:
    table = pa.table(
        {
            "eid": _sample_ids(),
            "trait1": [1, 0, 1, 0],
        }
    )
    path.mkdir(parents=True, exist_ok=True)
    out = path / "phenotypes.parquet"
    pq.write_table(table, out)
    return out


def write_minimal_covariates(path: pathlib.Path) -> pathlib.Path:
    ids = _sample_ids()
    table = pa.table(
        {
            "eid": ids,
            "Sex": [0, 1, 0, 1],
            "PC1": [0.1, 0.2, 0.3, 0.4],
            "PC2": [1.0, 2.0, 3.0, 4.0],
            "PC3": [10.0, 20.0, 30.0, 40.0],
            "EstimatedAge": [30.0, 40.0, 50.0, 60.0],
        }
    )
    path.mkdir(parents=True, exist_ok=True)
    out = path / "covariates.parquet"
    pq.write_table(table, out)
    return out


def build_minimal_gwas_config(root: pathlib.Path) -> GwasConfig:
    plink_prefix = root / "plink"
    roar_out = root / "genetic.roar"
    pheno_dir = root / "phenotypes"
    covar_dir = root / "covariates"

    bed, bim, fam = write_minimal_plink(plink_prefix)
    write_minimal_phenotype(pheno_dir)
    write_minimal_covariates(covar_dir)

    ConvertConfig(
        f"{roar_out}/",
        bed=str(bed),
        bim=str(bim),
        fam=str(fam),
        threads=1,
        write_mode="overwrite",
        rows_per_batch=250,
        batches_per_file=2,
    ).run()

    return GwasConfig(
        str(roar_out),
        str(pheno_dir),
        str(root / "gwas_out"),
        covariate_data=str(covar_dir),
        phenotypes=["trait1"],
        threads=1,
        block_size=1000,
        sample_id_column="eid",
        write_mode="overwrite",
        fet_min_cell_count=1,
    )

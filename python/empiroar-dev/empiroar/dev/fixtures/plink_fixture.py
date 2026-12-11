"""Minimal PLINK triplet for fast native convert / variant-filter tests."""

from __future__ import annotations

from pathlib import Path

PLINK_BED_MAGIC = bytes([0x6C, 0x1B, 0x01])


def write_mini_plink(dir_path: Path) -> tuple[Path, Path, Path]:
    """Write a tiny bed/bim/fam triplet (3 variants, 2 samples) under ``dir_path``."""
    dir_path.mkdir(parents=True, exist_ok=True)
    bed_path = dir_path / "mini.bed"
    bim_path = dir_path / "mini.bim"
    fam_path = dir_path / "mini.fam"

    bim_lines = [
        f"{chrom}\tchr{chrom}:{pos}:A:T\t0\t{pos}\tA\tT"
        for chrom, pos in (("1", 1000), ("1", 1100), ("2", 2000))
    ]
    bim_path.write_text("\n".join(bim_lines) + "\n")
    fam_path.write_text(
        "FAM1\tIND1\t0\t0\t1\t-9\nFAM1\tIND2\t0\t0\t2\t-9\n",
        encoding="utf-8",
    )
    bed_path.write_bytes(
        PLINK_BED_MAGIC
        + bytes(
            [
                0b00_01_10_11,
                0b00_00_00_00,
                0b01_01_01_01,
                0b10_10_10_10,
            ]
        )
    )
    return bed_path, bim_path, fam_path

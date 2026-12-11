"""Synthetic PLINK bed/bim/fam fixture generator.

The genotypes are hand-designed so the window contains pairs spanning the
r2/D' plane: strong-LD (high r2, high D'), a rare-variant nested pair
(low r2, high D' -- the case OR filtering exists for), and near-independent
pairs (low r2, low D'). Everything is missing-free and biallelic so PLINK
1.9's composite `--r2` matches empiroar's composite kernel to tolerance.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Variant ids are chr:pos:ref:alt so PLINK's SNP_A/SNP_B (taken from the BIM id
# column) line up exactly with empiroar's variant1/variant2, giving an exact
# pair join with no id remapping.
CHROM = "chr1"


@dataclass(frozen=True)
class FixturePaths:
    prefix: Path
    """Path prefix (no extension); .bed/.bim/.fam sit alongside it."""

    variant_ids: list[str]
    """Variant ids in file (BIM) order."""

    genotype_matrix: np.ndarray
    """(n_variants, n_samples) ALT-dosage matrix in {0,1,2}, BIM order.

    Exposed so the oracle can compute the composite (Weir) D' reference
    directly from genotypes, since PLINK has no composite D' output.
    """


def _build_genotypes(
    n_samples: int, rng: np.random.Generator
) -> tuple[np.ndarray, list[int]]:
    """Return an (n_variants, n_samples) ALT-dosage matrix in {0,1,2} plus positions.

    Column j is one variant. The layout deliberately produces a spread of
    (r2, D') outcomes within a single window.
    """
    cols: list[np.ndarray] = []

    # 1. A common variant, ALT dosage ~0.3 frequency, used as the anchor for
    #    several relationships below.
    anchor = rng.binomial(2, 0.3, size=n_samples)
    cols.append(anchor)

    # 2. Strong LD with the anchor: high r2 AND high D' (near-identical).
    strong = anchor.copy()
    flip = rng.random(n_samples) < 0.03
    strong[flip] = np.clip(2 - strong[flip], 0, 2)
    cols.append(strong)

    # 3. Rare-variant nested pair: a rare ALT allele that only appears on
    #    anchor-ALT carriers. Complete LD (|D'| ~ 1) but low r2 because the
    #    frequencies differ sharply. This is the pair OR filtering must rescue.
    rare = np.zeros(n_samples, dtype=np.int64)
    anchor_carriers = np.where(anchor >= 1)[0]
    take = anchor_carriers[: max(2, anchor_carriers.size // 8)]
    rare[take] = 1
    cols.append(rare)

    # 4. A moderate-LD variant: partial correlation with the anchor.
    moderate = anchor.copy()
    noise = rng.random(n_samples) < 0.35
    moderate[noise] = rng.binomial(2, 0.3, size=int(noise.sum()))
    cols.append(moderate)

    # 5-8. Near-independent common variants (low r2, low D' with the anchor and
    #      with each other, mostly).
    for freq in (0.5, 0.2, 0.45, 0.15):
        cols.append(rng.binomial(2, freq, size=n_samples))

    matrix = np.vstack(cols).astype(np.int64)
    # Positions 10 bp apart so every pair is comfortably inside a 1 Mb window.
    positions = [1000 + 10 * i for i in range(matrix.shape[0])]

    # Guard against a degenerate (monomorphic) column that would make LD
    # undefined; nudge by injecting a single alt if needed.
    for i in range(matrix.shape[0]):
        row = matrix[i]
        if row.min() == row.max():
            row[0] = 1 if row[0] != 1 else 0
    return matrix, positions


def _dosage_to_bed_bytes(dosage_col: np.ndarray) -> bytes:
    """Encode one variant's ALT dosages into a PLINK1 .bed variant block.

    PLINK1 packs 4 samples per byte, 2 bits each, low sample in low bits. The
    2-bit codes (PLINK convention): 00 = hom A1, 10 = het, 11 = hom A2,
    01 = missing. We treat A1 as ALT and A2 as REF, and store the BIM with
    A1=ALT so `--r2` counts the ALT allele. Dosage (ALT count) maps as:
    2 -> 00 (hom A1/ALT), 1 -> 10 (het), 0 -> 11 (hom A2/REF).
    """
    code_for = {2: 0b00, 1: 0b10, 0: 0b11}
    n = dosage_col.shape[0]
    out = bytearray()
    for base in range(0, n, 4):
        byte = 0
        for k in range(4):
            idx = base + k
            if idx >= n:
                break
            code = code_for[int(dosage_col[idx])]
            byte |= code << (2 * k)
        out.append(byte)
    return bytes(out)


def write_plink_fixture(
    out_dir: Path,
    *,
    n_samples: int = 400,
    seed: int = 20260812,
    prefix_name: str = "ld_or",
) -> FixturePaths:
    """Write a small PLINK1 bed/bim/fam trio and return its paths + variant ids."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    matrix, positions = _build_genotypes(n_samples, rng)
    n_variants = matrix.shape[0]

    prefix = out_dir / prefix_name
    variant_ids: list[str] = []

    # .bim: chrom, id, cM, pos, A1(ALT), A2(REF). Ids are chr:pos:ref:alt.
    ref, alt = "A", "T"
    with (prefix.with_suffix(".bim")).open("w") as bim:
        for i in range(n_variants):
            pos = positions[i]
            vid = f"{CHROM}:{pos}:{ref}:{alt}"
            variant_ids.append(vid)
            # numeric chromosome for PLINK1 (chr1 -> 1)
            bim.write(f"1\t{vid}\t0\t{pos}\t{alt}\t{ref}\n")

    # .fam: FID IID PAT MAT SEX PHENO (all placeholder).
    with (prefix.with_suffix(".fam")).open("w") as fam:
        for s in range(n_samples):
            iid = f"s{s:05d}"
            fam.write(f"{iid} {iid} 0 0 0 -9\n")

    # .bed: magic bytes + variant-major blocks.
    with (prefix.with_suffix(".bed")).open("wb") as bed:
        bed.write(struct.pack("BBB", 0x6C, 0x1B, 0x01))  # magic + variant-major
        for i in range(n_variants):
            bed.write(_dosage_to_bed_bytes(matrix[i]))

    return FixturePaths(
        prefix=prefix, variant_ids=variant_ids, genotype_matrix=matrix
    )

"""Generate a synthetic PLINK 1 (.bed/.bim/.fam) fixture for the benchmark.

The genotype matrix is drawn so the minor-allele-frequency (MAF) spectrum is
dominated by rare variants, matching the observation that ~81% of
UKB imputed variants are rejected by a MAF threshold. Those rare variants are
the ones the filter must decode-and-reject, so a realistic rare fraction is what
makes the throughput number meaningful.

Encoding reference (PLINK 1 .bed, variant-major):
    magic bytes: 0x6c 0x1b 0x01
    2 bits per genotype, 4 samples per byte, sample j in bits [2*(j%4)].
    code 0b00 = hom A1/A1 (2 A1 copies)
    code 0b01 = missing
    code 0b10 = het          (1 A1 copy)
    code 0b11 = hom A2/A2     (0 A1 copies)
A1 is the first allele column of the .bim (the ALT/minor allele here), A2 the
second (REF). The .bim variant id is the canonical ``chrom:pos:REF:ALT`` so the
converted dataset carries parseable CPRA ids.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_BED_MAGIC = bytes([0x6C, 0x1B, 0x01])
# Dosage (# ALT/A1 copies) -> PLINK 2-bit code.
_DOSAGE_TO_CODE = np.array([0b11, 0b10, 0b00], dtype=np.uint8)
_MISSING_CODE = np.uint8(0b01)


@dataclass(frozen=True)
class PlinkFixtureSpec:
    """Parameters controlling the synthetic fixture."""

    n_variants: int
    n_samples: int
    # Fraction of variants drawn below `min_maf` (rejected by the MAF filter).
    rare_fraction: float = 0.81
    # MAF threshold the benchmark will filter on; rare variants sit below it.
    min_maf: float = 0.01
    # Per-genotype missing rate (kept well under a typical max-missing gate).
    missing_rate: float = 0.005
    n_chromosomes: int = 22
    seed: int = 42


def _draw_mafs(spec: PlinkFixtureSpec, rng: np.random.Generator) -> np.ndarray:
    """Draw per-variant MAFs: a rare majority below `min_maf`, a common tail above."""
    n_rare = int(round(spec.n_variants * spec.rare_fraction))
    n_common = spec.n_variants - n_rare
    # Rare: uniform in a low band strictly below the threshold.
    rare = rng.uniform(0.5 / spec.n_samples, spec.min_maf * 0.9, size=n_rare)
    # Common: comfortably above the threshold, up to 0.5.
    common = rng.uniform(spec.min_maf * 1.5, 0.5, size=n_common)
    mafs = np.concatenate([rare, common])
    rng.shuffle(mafs)
    return mafs


def _pack_variant_row(codes: np.ndarray) -> bytes:
    """Pack a length-`n_samples` array of 2-bit codes into a variant-major byte row."""
    n = codes.shape[0]
    pad = (-n) % 4
    if pad:
        codes = np.concatenate([codes, np.zeros(pad, dtype=np.uint8)])
    quads = codes.reshape(-1, 4)
    packed = quads[:, 0] | (quads[:, 1] << 2) | (quads[:, 2] << 4) | (quads[:, 3] << 6)
    return packed.astype(np.uint8).tobytes()


def write_plink_fixture(spec: PlinkFixtureSpec, out_prefix: Path) -> dict[str, int]:
    """Write ``<out_prefix>.{bed,bim,fam}`` and return a small summary dict."""
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(spec.seed)
    mafs = _draw_mafs(spec, rng)

    # Distribute variants across chromosomes with strictly increasing positions
    # per chromosome (the writer output must stay position-monotone per chrom).
    per_chrom = int(np.ceil(spec.n_variants / spec.n_chromosomes))

    bed_path = out_prefix.with_suffix(".bed")
    bim_path = out_prefix.with_suffix(".bim")
    fam_path = out_prefix.with_suffix(".fam")

    with fam_path.open("w", encoding="utf-8") as fam:
        for s in range(spec.n_samples):
            sid = f"sample_{s}"
            fam.write(f"{sid} {sid} 0 0 0 -9\n")

    n_below = 0
    with bed_path.open("wb") as bed, bim_path.open("w", encoding="utf-8") as bim:
        bed.write(_BED_MAGIC)
        for v in range(spec.n_variants):
            maf = float(mafs[v])
            if maf < spec.min_maf:
                n_below += 1
            dosage = rng.binomial(2, maf, size=spec.n_samples).astype(np.uint8)
            codes = _DOSAGE_TO_CODE[dosage]
            if spec.missing_rate > 0.0:
                miss = rng.random(spec.n_samples) < spec.missing_rate
                codes = np.where(miss, _MISSING_CODE, codes).astype(np.uint8)
            bed.write(_pack_variant_row(codes))

            chrom_idx = v // per_chrom
            chrom = f"chr{min(chrom_idx + 1, spec.n_chromosomes)}"
            pos = 1000 + (v % per_chrom) * 10
            vid = f"{chrom}:{pos}:A:T"
            # bim: chrom  id  cm  pos  A1(ALT)  A2(REF)
            bim.write(f"{chrom}\t{vid}\t0\t{pos}\tT\tA\n")

    # Sanity: .bed size == magic + n_variants * ceil(n_samples/4).
    row_bytes = (spec.n_samples + 3) // 4
    expected = 3 + spec.n_variants * row_bytes
    actual = bed_path.stat().st_size
    if actual != expected:
        raise RuntimeError(
            f"bed size mismatch: expected {expected}, wrote {actual} "
            f"(struct guard: {struct.calcsize('B')})"
        )

    return {
        "n_variants": spec.n_variants,
        "n_samples": spec.n_samples,
        "n_variants_below_min_maf": n_below,
    }

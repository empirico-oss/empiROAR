#!/usr/bin/env python3
# /// script
# dependencies = [
#   "numpy",
# ]
# ///
"""
Reorder a PLINK BED file's sample order.

Creates a new BED/BIM/FAM triplet where samples are in reversed (or shuffled)
order. The genotype data in the BED is physically reordered to match.

PLINK BED format (SNP-major mode):
  - 3-byte magic header: 0x6C 0x1B 0x01
  - For each variant: ceil(N_samples / 4) bytes, 2 bits per sample
  - Genotype encoding per 2-bit pair: 00=hom_ref, 01=het, 10=missing, 11=hom_alt
"""

from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bed-prefix", required=True, help="Input PLINK prefix (no extension)")
    parser.add_argument("--bim", help="Input BIM path (default: <prefix>.bim)")
    parser.add_argument("--fam", help="Input FAM path (default: <prefix>.fam)")
    parser.add_argument("--output-prefix", required=True, help="Output PLINK prefix")
    parser.add_argument(
        "--order",
        choices=["reverse", "shuffle"],
        default="reverse",
        help="Reordering strategy (default: reverse)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffle")
    return parser.parse_args()


def reorder_bed(
    bed_path: Path,
    n_samples: int,
    n_variants: int,
    permutation: np.ndarray,
    output_path: Path,
) -> None:
    bytes_per_variant = math.ceil(n_samples / 4)

    with open(bed_path, "rb") as f:
        magic = f.read(3)
        if magic != b"\x6c\x1b\x01":
            raise ValueError(f"Not a valid SNP-major BED file: {bed_path}")
        bed_data = f.read()

    expected_size = bytes_per_variant * n_variants
    if len(bed_data) != expected_size:
        raise ValueError(
            f"BED data size mismatch: got {len(bed_data)}, "
            f"expected {expected_size} ({n_variants} variants x {bytes_per_variant} bytes)"
        )

    new_bytes_per_variant = math.ceil(n_samples / 4)
    new_bed_data = bytearray(new_bytes_per_variant * n_variants)

    for var_idx in range(n_variants):
        offset = var_idx * bytes_per_variant
        variant_bytes = bed_data[offset : offset + bytes_per_variant]

        genotypes = np.zeros(n_samples, dtype=np.uint8)
        for sample_idx in range(n_samples):
            byte_idx = sample_idx // 4
            bit_idx = (sample_idx % 4) * 2
            genotypes[sample_idx] = (variant_bytes[byte_idx] >> bit_idx) & 0x03

        reordered = genotypes[permutation]

        new_offset = var_idx * new_bytes_per_variant
        for sample_idx in range(n_samples):
            byte_idx = sample_idx // 4
            bit_idx = (sample_idx % 4) * 2
            new_bed_data[new_offset + byte_idx] |= reordered[sample_idx] << bit_idx

    with open(output_path, "wb") as f:
        f.write(b"\x6c\x1b\x01")
        f.write(new_bed_data)


def main() -> None:
    args = parse_args()
    bed_path = Path(f"{args.bed_prefix}.bed")
    bim_path = Path(args.bim) if args.bim else Path(f"{args.bed_prefix}.bim")
    fam_path = Path(args.fam) if args.fam else Path(f"{args.bed_prefix}.fam")

    with open(fam_path) as f:
        fam_lines = f.readlines()
    n_samples = len(fam_lines)

    with open(bim_path) as f:
        n_variants = sum(1 for _ in f)

    print(f"Input: {n_samples} samples, {n_variants} variants")
    print(f"Order: {args.order}")

    if args.order == "reverse":
        permutation = np.arange(n_samples)[::-1]
    else:
        rng = np.random.default_rng(seed=args.seed)
        permutation = rng.permutation(n_samples)

    print(f"First 5 sample mapping: {list(permutation[:5])}")
    print(f"Original first 3 IIDs: {[l.split()[1] for l in fam_lines[:3]]}")
    reordered_fam = [fam_lines[i] for i in permutation]
    print(f"Reordered first 3 IIDs: {[l.split()[1] for l in reordered_fam[:3]]}")

    out_bed = Path(f"{args.output_prefix}.bed")
    out_bim = Path(f"{args.output_prefix}.bim")
    out_fam = Path(f"{args.output_prefix}.fam")
    out_bed.parent.mkdir(parents=True, exist_ok=True)

    print("Reordering BED file...")
    reorder_bed(bed_path, n_samples, n_variants, permutation, out_bed)

    shutil.copy2(bim_path, out_bim)

    with open(out_fam, "w") as f:
        f.writelines(reordered_fam)

    print(f"Output: {args.output_prefix}.{{bed,bim,fam}}")
    print(f"BED size: {out_bed.stat().st_size} bytes")


if __name__ == "__main__":
    main()

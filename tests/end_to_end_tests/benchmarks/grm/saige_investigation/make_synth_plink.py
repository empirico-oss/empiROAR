#!/usr/bin/env python3
"""Generate fully synthetic PLINK1 (.bed/.bim/.fam) genotypes for a SAIGE
sparse-GRM reproducer. No real/proprietary samples.

The data are drawn so a sparse GRM is meaningful and shareable:
  * `--samples` unrelated founders with per-marker MAF ~ U(min_maf, 0.5),
  * a few duplicated / first-degree related pairs injected (so SAIGE finds
    related pairs), and
  * a controllable missing-genotype rate.

SNP-major PLINK1 .bed is written directly (magic 6c 1b 01). Genotype 2-bit
codes: 00=hom A1 (dosage-of-A1 2), 01=missing, 10=het (1), 11=hom A2 (0).
We store ALT (A2) as the counted allele so ALT-dosage = {0,1,2} maps to codes
{11,10,00}; missing -> 01.

Usage:
  python make_synth_plink.py --out /tmp/synth --samples 2000 --markers 2000 \
      --missing 0.01 --related-pairs 20 --seed 12345
"""

from __future__ import annotations

import argparse

import numpy as np


def alt_dosage_to_bed_codes(dos: np.ndarray, missing_mask: np.ndarray) -> np.ndarray:
    """Map ALT dosage {0,1,2} + missing to PLINK 2-bit codes.

    PLINK1 code (per sample, 2 bits, LSB first): 00 hom-A1, 01 missing,
    10 het, 11 hom-A2. With ALT=A2 as counted allele:
      dosage 2 -> hom A2 -> 11 (3)
      dosage 1 -> het    -> 10 (2)
      dosage 0 -> hom A1 -> 00 (0)
      missing            -> 01 (1)
    """
    codes = np.zeros(dos.shape, dtype=np.uint8)
    codes[dos == 2] = 0b11
    codes[dos == 1] = 0b10
    codes[dos == 0] = 0b00
    codes[missing_mask] = 0b01
    return codes


def write_bed(path_prefix: str, dosage: np.ndarray, missing: np.ndarray,
              sample_ids: list[str], chrom_pos: list[tuple[int, int]]) -> None:
    """dosage/missing are (markers x samples). Write SNP-major .bed/.bim/.fam."""
    m, n = dosage.shape
    nbyte = (n + 3) // 4
    with open(path_prefix + ".bed", "wb") as fh:
        fh.write(bytes([0x6C, 0x1B, 0x01]))
        for j in range(m):
            codes = alt_dosage_to_bed_codes(dosage[j], missing[j])
            packed = np.zeros(nbyte, dtype=np.uint8)
            for i in range(n):
                packed[i >> 2] |= int(codes[i]) << (2 * (i & 3))
            fh.write(packed.tobytes())
    with open(path_prefix + ".fam", "w") as fh:
        for sid in sample_ids:
            fh.write(f"{sid} {sid} 0 0 0 -9\n")
    with open(path_prefix + ".bim", "w") as fh:
        for j, (c, pos) in enumerate(chrom_pos):
            # A1=ref (col5), A2=alt (col6); counted allele in .bed is A1 by
            # PLINK convention, but we stored ALT dosage as A1-count above via
            # the code mapping (dosage 2 -> 00). Keep alleles simple.
            fh.write(f"{c}\tsnp{j}\t0\t{pos}\tA\tG\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--markers", type=int, default=2000)
    ap.add_argument("--min-maf", type=float, default=0.05)
    ap.add_argument("--missing", type=float, default=0.0,
                    help="per-genotype missing probability")
    ap.add_argument("--related-pairs", type=int, default=20,
                    help="inject this many near-duplicate related pairs")
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    n, m = args.samples, args.markers

    maf = rng.uniform(args.min_maf, 0.5, size=m)
    # ALT dosage ~ Binomial(2, maf) per marker (HWE), independent founders
    dosage = rng.binomial(2, maf[:, None], size=(m, n)).astype(np.int8)

    # inject related pairs: copy a founder to a new column with a few mismatches
    ids = [f"S{idx:06d}" for idx in range(n)]
    for k in range(min(args.related_pairs, n // 2)):
        a = 2 * k
        b = 2 * k + 1
        # make b a first-degree-ish relative: 50% of markers copied from a
        copy = rng.random(m) < 0.5
        dosage[copy, b] = dosage[copy, a]

    missing = np.zeros((m, n), dtype=bool)
    if args.missing > 0:
        missing = rng.random((m, n)) < args.missing

    chrom_pos = [(1, 1000 + 10 * j) for j in range(m)]
    write_bed(args.out, dosage, missing, ids, chrom_pos)
    print(f"wrote {args.out}.bed/.bim/.fam : {n} samples x {m} markers, "
          f"missing~{args.missing}, related_pairs={args.related_pairs}, seed={args.seed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

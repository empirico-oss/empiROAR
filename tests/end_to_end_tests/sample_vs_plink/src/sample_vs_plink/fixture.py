"""Synthetic multi-chromosome PLINK bed/bim/fam fixture for sampling comparison.

The fixture is deliberately larger and more heterogeneous than the LD oracle
fixtures because the question here is *distributional*: does a random variant
sample preserve the genome-wide structure of the panel?

To make the distributional checks meaningful the panel has

  - several chromosomes of *unequal* size (so a per-chromosome proportionality
    test can fail if a sampler is biased toward one contig), and
  - a broad, log-uniform minor-allele-frequency (MAF) spectrum from rare to
    common (so a MAF-bias test can fail if a sampler preferentially keeps common
    or rare variants).

Variant ids are ``chr{c}:{pos}:{ref}:{alt}`` so they line up verbatim between
PLINK (BIM column 2, echoed by ``--write-snplist``) and empiroar (the
``genetic_entity_id`` produced by ``convert --ref-from-id``), giving an exact
id join with no remapping.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REF, ALT = "A", "T"


@dataclass(frozen=True)
class Fixture:
    """Paths and ground-truth metadata for a generated PLINK fixture."""

    prefix: Path
    """Path prefix (no extension); .bed/.bim/.fam sit alongside it."""

    variant_ids: list[str]
    """Variant ids in BIM order (``chr{c}:{pos}:{ref}:{alt}``)."""

    chrom_of: dict[str, str]
    """variant id -> chromosome label (``chr1`` ...)."""

    maf_of: dict[str, float]
    """variant id -> minor-allele frequency in ``[0, 0.5]`` from the full panel."""

    @property
    def chrom_sizes(self) -> dict[str, int]:
        sizes: dict[str, int] = {}
        for vid in self.variant_ids:
            c = self.chrom_of[vid]
            sizes[c] = sizes.get(c, 0) + 1
        return sizes


def _dosage_to_bed_bytes(dosage_col: np.ndarray) -> bytes:
    """Encode one variant's ALT dosages into a PLINK1 .bed variant block.

    PLINK1 packs 4 samples per byte, 2 bits each, low sample in low bits. Codes:
    ``00`` = hom A1, ``10`` = het, ``11`` = hom A2, ``01`` = missing. We store
    the BIM with A1=ALT so the ALT dosage maps as ``2 -> 00``, ``1 -> 10``,
    ``0 -> 11`` (data is missing-free).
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
            byte |= code_for[int(dosage_col[idx])] << (2 * k)
        out.append(byte)
    return bytes(out)


def write_fixture(
    out_dir: Path,
    *,
    n_samples: int = 500,
    chrom_sizes: dict[str, int] | None = None,
    seed: int = 20260902,
    prefix_name: str = "sample_panel",
) -> Fixture:
    """Write a multi-chromosome PLINK1 trio and return ids + ground truth.

    ``chrom_sizes`` maps a chromosome label to its variant count; the default
    gives three unequal chromosomes (4000/3000/2000) for the proportionality
    check.
    """
    if chrom_sizes is None:
        chrom_sizes = {"chr1": 4000, "chr2": 3000, "chr3": 2000}
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    prefix = out_dir / prefix_name

    variant_ids: list[str] = []
    chrom_of: dict[str, str] = {}
    maf_of: dict[str, float] = {}
    bim_lines: list[str] = []
    bed_blocks: list[bytes] = []

    for chrom, n_variants in chrom_sizes.items():
        # numeric chromosome code for the BIM (chr1 -> 1); the id keeps the
        # chr-prefixed spelling so it matches empiroar's canonical id.
        chrom_num = chrom.removeprefix("chr")
        # Log-uniform ALT frequency spectrum spanning rare -> common.
        alt_freq = 10.0 ** rng.uniform(np.log10(0.01), np.log10(0.5), size=n_variants)
        for i in range(n_variants):
            pos = (i + 1) * 137  # arbitrary, unique within a chromosome
            vid = f"{chrom}:{pos}:{REF}:{ALT}"

            dosage = rng.binomial(2, alt_freq[i], size=n_samples).astype(np.int64)
            if dosage.min() == dosage.max():  # avoid monomorphic (undefined MAF)
                dosage[0] = 1 if dosage[0] != 1 else 0
            af = float(dosage.mean()) / 2.0
            maf = min(af, 1.0 - af)

            variant_ids.append(vid)
            chrom_of[vid] = chrom
            maf_of[vid] = maf
            bim_lines.append(f"{chrom_num}\t{vid}\t0\t{pos}\t{ALT}\t{REF}\n")
            bed_blocks.append(_dosage_to_bed_bytes(dosage))

    with prefix.with_suffix(".bim").open("w") as bim:
        bim.writelines(bim_lines)

    with prefix.with_suffix(".fam").open("w") as fam:
        for s in range(n_samples):
            iid = f"s{s:05d}"
            fam.write(f"{iid} {iid} 0 0 0 -9\n")

    with prefix.with_suffix(".bed").open("wb") as bed:
        bed.write(struct.pack("BBB", 0x6C, 0x1B, 0x01))  # magic + variant-major
        for block in bed_blocks:
            bed.write(block)

    return Fixture(
        prefix=prefix,
        variant_ids=variant_ids,
        chrom_of=chrom_of,
        maf_of=maf_of,
    )

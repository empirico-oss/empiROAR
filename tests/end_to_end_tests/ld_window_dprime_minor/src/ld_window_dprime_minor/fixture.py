"""Synthetic PLINK bed/bim/fam fixture that isolates minor-allele linkage cases.

Unlike the sibling ``ld_window_or_filter`` fixture (which uses random genotypes
to spread the r2/D' plane), this fixture hand-builds a handful of variant pairs
whose per-locus allele frequencies and composite-LD direction are known exactly,
so the minor-allele vs ALT-allele referencing of the signed D' gates can be
asserted deterministically.

Design of the isolated pairs (all built from an "anchor" that is ALT-minor):

  * ``bothminor_coupled``  — both loci ALT-minor, minor alleles coupled
                             (minor_sign +, alt_sign +).  Rescued by a positive
                             ``--window-dprime-minor``.
  * ``altmajor_divergent`` — ALT is the *major* allele at one locus (so REF is
                             minor there).  ALT dosages positively correlated
                             (alt_sign +), but the two *minor* alleles are in
                             repulsion (minor_sign -).  This is the pair that
                             distinguishes ``--window-dprime-minor`` from
                             ``--window-dprime-signed``.
  * ``bothminor_repulsed`` — both loci ALT-minor, minor alleles in repulsion
                             (minor_sign -, alt_sign -).
  * ``refminor_coupled``   — ALT is major at *both* loci (REF minor at both),
                             minor (=REF) alleles coupled (minor_sign +).  The
                             ALT-referenced sign is also + here (two flips
                             cancel), so this checks the XOR flip logic.

Every variant is biallelic and missing-free.  Variant ids are ``chr:pos:ref:alt``
so PLINK ``ID_A``/``ID_B`` line up exactly with empiroar ``variant1``/``variant2``.
The genotype matrix is exposed so the oracle can recompute allele frequencies
and the minor-referenced signed D' straight from genotypes.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CHROM = "chr1"
REF, ALT = "A", "T"


@dataclass(frozen=True)
class PairSpec:
    """A named, hand-designed pair: the two BIM-order variant indices plus a
    human-readable description of the linkage/frequency configuration it isolates.
    """

    label: str
    left_index: int
    right_index: int
    note: str


@dataclass(frozen=True)
class FixturePaths:
    prefix: Path
    """Path prefix (no extension); .bed/.bim/.fam sit alongside it."""

    variant_ids: list[str]
    """Variant ids in file (BIM) order (``chr:pos:ref:alt``)."""

    genotype_matrix: np.ndarray
    """(n_variants, n_samples) ALT-dosage matrix in {0,1,2}, BIM order."""

    pair_specs: list[PairSpec]
    """The isolated, a-priori-known pairs the tests assert on."""


def _carriers(n_samples: int, hom_idx: list[int], het_idx: list[int]) -> np.ndarray:
    """Build one variant's ALT-dosage column from explicit carrier index lists."""
    col = np.zeros(n_samples, dtype=np.int64)
    for i in hom_idx:
        col[i] = 2
    for i in het_idx:
        col[i] = 1
    return col


def _build_genotypes(n_samples: int) -> tuple[np.ndarray, list[int], list[PairSpec]]:
    """Return (matrix, positions, pair_specs) with fully deterministic dosages.

    Column layout (index -> role):
      0  anchor_a   : ALT-minor common-ish anchor (freq ~0.15)
      1  sub_a      : ALT-minor rare, carriers a strict subset of anchor_a
                      -> (0,1) both-ALT-minor coupled
      2  major_b    : ALT-major (freq ~0.85); ALT dosage tracks anchor_a's ALT
                      -> (0,2) alt-coupled but minor(=REF at 2)-repulsed
      3  anchor_c   : ALT-minor anchor (freq ~0.15), independent carriers
      4  repel_c    : ALT-minor; its ALT carriers avoid anchor_c's ALT carriers
                      -> (3,4) both-ALT-minor repulsed
      5  major_d    : ALT-major (freq ~0.85)
      6  major_e    : ALT-major (freq ~0.85); REF (minor) alleles coupled with
                      major_d -> (5,6) ref-minor coupled (two flips cancel)
    """
    cols: list[np.ndarray] = []

    # 0. anchor_a: ALT-minor. 60 ALT alleles over 2*n; put hets on 0..40, homs 0..10.
    anchor_a = _carriers(
        n_samples, hom_idx=list(range(0, 10)), het_idx=list(range(10, 50))
    )
    cols.append(anchor_a)

    # 1. sub_a: rare ALT, carriers strictly inside anchor_a's ALT carriers.
    #    -> complete coupling of the two ALT (minor) alleles, |D'| ~ 1, low r2.
    sub_a = _carriers(n_samples, hom_idx=[], het_idx=list(range(0, 6)))
    cols.append(sub_a)

    # 2. major_b: ALT is the MAJOR allele (REF minor). ALT-hom everywhere except
    #    a REF (minor-allele) block placed strictly OFF anchor_a's ALT carriers
    #    (samples 100..130). Then anchor_a's ALT carriers are all ALT-hom here,
    #    so the two ALT dosages are POSITIVELY correlated (alt_sign +), yet the
    #    minor allele at this locus (REF) is in repulsion with anchor_a's ALT
    #    minor allele (minor_sign -). This is the divergence pair.
    major_b = np.full(n_samples, 2, dtype=np.int64)
    for i in range(100, 130):
        major_b[i] = 0
    for i in range(130, 150):
        major_b[i] = 1
    cols.append(major_b)

    # 3. anchor_c: ALT-minor anchor with a disjoint carrier set (samples 50..100).
    anchor_c = _carriers(
        n_samples, hom_idx=list(range(50, 60)), het_idx=list(range(60, 100))
    )
    cols.append(anchor_c)

    # 4. repel_c: ALT-minor; ALT carriers placed where anchor_c is REF-hom, so
    #    the two minor (ALT) alleles are in repulsion (minor_sign -, alt_sign -).
    repel_c = _carriers(
        n_samples, hom_idx=list(range(100, 108)), het_idx=list(range(108, 140))
    )
    cols.append(repel_c)

    # 5. major_d: ALT-major (freq ~0.85). REF minor.
    major_d = _carriers(
        n_samples, hom_idx=list(range(0, 130)), het_idx=list(range(130, 150))
    )
    cols.append(major_d)

    # 6. major_e: ALT-major, built so its REF (minor) allele coincides with
    #    major_d's REF (minor) allele -> minor alleles coupled. Two per-locus
    #    flips (both ALT major) cancel, so alt_sign is also + here.
    major_e = major_d.copy()
    cols.append(major_e)

    matrix = np.vstack(cols).astype(np.int64)
    positions = [1000 + 20 * i for i in range(matrix.shape[0])]

    pair_specs = [
        PairSpec("bothminor_coupled", 0, 1, "both ALT-minor, minor alleles coupled"),
        PairSpec(
            "altmajor_divergent",
            0,
            2,
            "ALT major at right; alt-coupled, minor-repulsed",
        ),
        PairSpec("bothminor_repulsed", 3, 4, "both ALT-minor, minor alleles repulsed"),
        PairSpec(
            "refminor_coupled", 5, 6, "ALT major at both; REF(minor) alleles coupled"
        ),
    ]

    # Guard against any accidentally-monomorphic column (LD undefined).
    for i in range(matrix.shape[0]):
        row = matrix[i]
        if row.min() == row.max():
            raise AssertionError(f"variant {i} is monomorphic; fixture is degenerate")

    return matrix, positions, pair_specs


def _dosage_to_bed_bytes(dosage_col: np.ndarray) -> bytes:
    """Encode one variant's ALT dosages into a PLINK1 .bed variant block.

    A1=ALT, A2=REF. Dosage (ALT count) maps as 2 -> 00 (hom A1/ALT),
    1 -> 10 (het), 0 -> 11 (hom A2/REF); 4 samples per byte, low sample low bits.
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


def write_plink_fixture(
    out_dir: Path,
    *,
    n_samples: int = 200,
    prefix_name: str = "ld_dprime_minor",
) -> FixturePaths:
    """Write the deterministic PLINK1 bed/bim/fam trio and return its metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    matrix, positions, pair_specs = _build_genotypes(n_samples)
    n_variants = matrix.shape[0]

    prefix = out_dir / prefix_name
    variant_ids: list[str] = []

    with (prefix.with_suffix(".bim")).open("w") as bim:
        for i in range(n_variants):
            pos = positions[i]
            vid = f"{CHROM}:{pos}:{REF}:{ALT}"
            variant_ids.append(vid)
            # numeric chromosome for PLINK1; A1=ALT, A2=REF.
            bim.write(f"1\t{vid}\t0\t{pos}\t{ALT}\t{REF}\n")

    with (prefix.with_suffix(".fam")).open("w") as fam:
        for s in range(n_samples):
            iid = f"s{s:05d}"
            fam.write(f"{iid} {iid} 0 0 0 -9\n")

    with (prefix.with_suffix(".bed")).open("wb") as bed:
        bed.write(struct.pack("BBB", 0x6C, 0x1B, 0x01))  # magic + variant-major
        for i in range(n_variants):
            bed.write(_dosage_to_bed_bytes(matrix[i]))

    return FixturePaths(
        prefix=prefix,
        variant_ids=variant_ids,
        genotype_matrix=matrix,
        pair_specs=pair_specs,
    )

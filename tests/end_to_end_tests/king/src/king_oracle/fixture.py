"""Tiny PLINK1 bed/bim/fam fixture covering KING-table edge cases.

The panel is small on purpose: the question is whether a KING-robust table
agrees with a released PLINK 2.0 binary on constructed pairs, not whether a
genome-wide scan finishes.

Pairs encoded in the genotype matrix:

  * ``ident_a`` / ``ident_b`` — identical on autosomes (kinship 0.5). They
    differ on the chrX SNP so a table that accidentally used X would not
    report 0.5. ``ident_b`` is a non-founder (father = ``ident_a``); the
    binary's table still reports the genotype estimator.
  * ``mixed_a`` / ``mixed_b`` — asymmetric mixed hets
    (``HET1_HOM2 != HET2_HOM1``).
  * ``mixed_a`` has a missing autosome call, so some pairs have ``NSNP``
    below the autosomal variant count.
  * ``hom_a`` / ``hom_b`` — no heterozygotes, so the estimator denominator
    is zero and kinship is ``-inf``.
  * one chrX SNP, which the binary excludes from KING.

Variant ids are ``chr{c}:{pos}:A:G`` so PLINK BIM ids and empiroar
``genetic_entity_id`` from ``convert --ref-from-id`` join verbatim.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path

IDENT_A = "ident_a"
IDENT_B = "ident_b"
MIXED_A = "mixed_a"
MIXED_B = "mixed_b"
HOM_A = "hom_a"
HOM_B = "hom_b"

SAMPLE_IDS: tuple[str, ...] = (IDENT_A, IDENT_B, MIXED_A, MIXED_B, HOM_A, HOM_B)

# 0 = hom A1, 1 = het, 2 = hom A2, None = missing.
# Order matches SAMPLE_IDS.
_AUTOSOMAL: tuple[tuple[int, tuple[int | None, ...]], ...] = (
    # pos, genotypes
    (100, (1, 1, 1, 0, 0, 0)),
    (200, (1, 1, 1, 0, 0, 2)),
    (300, (0, 0, 0, 1, 2, 2)),
    (400, (2, 2, 1, 2, 0, 0)),
    (500, (1, 1, None, 1, 2, 0)),
    (600, (0, 0, 2, 1, 2, 2)),
    (700, (2, 2, 0, 0, 0, 2)),
)
_CHRX_POS = 1000
_CHRX_GENOS: tuple[int | None, ...] = (0, 2, 1, 1, 1, 1)

# PLINK1 SNP-major 2-bit codes: 00 hom A1, 01 missing, 10 het, 11 hom A2.
_BED_CODE = {0: 0b00, 1: 0b10, 2: 0b11, None: 0b01}
Calls = tuple[int | None, ...]


@dataclass(frozen=True)
class Fixture:
    """Paths and ids for the generated PLINK trio."""

    prefix: Path
    sample_ids: tuple[str, ...]
    variant_ids: tuple[str, ...]
    autosomal_calls: tuple[Calls, ...]

    @property
    def n_autosomal(self) -> int:
        return len(self.autosomal_calls)


def _pack_variant(genos: tuple[int | None, ...]) -> bytes:
    """Encode one variant's calls into a PLINK1 .bed SNP-major block."""
    out = bytearray()
    for base in range(0, len(genos), 4):
        byte = 0
        for k in range(4):
            idx = base + k
            if idx >= len(genos):
                break
            byte |= _BED_CODE[genos[idx]] << (2 * k)
        out.append(byte)
    return bytes(out)


def write_fixture(out_dir: Path, *, prefix_name: str = "king_panel") -> Fixture:
    """Write the KING edge-case PLINK1 trio under ``out_dir``."""
    variants = [("1", pos, calls) for pos, calls in _AUTOSOMAL]
    variants.append(("X", _CHRX_POS, _CHRX_GENOS))
    return _write_panel(out_dir, prefix_name, SAMPLE_IDS, variants)


def write_dense_fixture(out_dir: Path, n_variants: int) -> Fixture:
    """Three identical het samples exercise both one- and two-pair SIMD kernels."""
    ids = ("A", "B", "C", "D", "E", "F")
    variants = [("1", i + 1, (1, 1, 1, 1 + i % 2, 0, 2)) for i in range(n_variants)]
    return _write_panel(out_dir, "dense", ids, variants)


def write_sparse_fixture(out_dir: Path) -> Fixture:
    """Two exceptions per site at most; the focal pair crosses a 64-sample boundary."""
    ids = tuple(f"S{i:02d}" for i in range(66))
    sites: list[Calls] = []

    def site(background: int | None, exceptions: dict[int, int | None]) -> None:
        sites.append(tuple(exceptions.get(i, background) for i in range(len(ids))))

    states = (0, 1, 2, None)
    for background, first, last in product((0, 2, None), states, states):
        site(background, {0: first, 65: last})
    # S00/S65: 6 IBS0, 31 HETHET, 7 vs 6 mixed hets => exactly 0.25.
    site(0, {0: 1})
    for _ in range(28):
        site(0, {0: 1, 65: 1})

    # Missing vs opposite homozygote is not IBS0, in either orientation.
    site(0, {1: None, 64: 2})
    site(2, {1: 0, 64: None})
    site(None, {1: 1, 64: 1})
    # A retained non-dyadic estimate checks the printed .kin0 precision.
    for _ in range(3):
        site(None, {20: 1, 30: 1})
    site(None, {20: 0, 30: 1})
    # A finite pair below the floor, distinct from the NaN/-inf exclusions.
    site(None, {60: 1, 61: 1})
    site(None, {60: 0, 61: 2})
    variants = [("1", pos, calls) for pos, calls in enumerate(sites, 1)]
    return _write_panel(out_dir, "sparse", ids, variants)


def _write_panel(
    out_dir: Path,
    prefix_name: str,
    sample_ids: tuple[str, ...],
    variants: list[tuple[str, int, Calls]],
) -> Fixture:
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / prefix_name

    variant_ids: list[str] = []
    bim_lines: list[str] = []
    bed_blocks: list[bytes] = []

    for chrom, pos, genos in variants:
        vid = f"chr{chrom}:{pos}:A:G"
        variant_ids.append(vid)
        bim_lines.append(f"{chrom}\t{vid}\t0\t{pos}\tA\tG\n")
        bed_blocks.append(_pack_variant(genos))

    with prefix.with_suffix(".bim").open("w") as bim:
        bim.writelines(bim_lines)

    with prefix.with_suffix(".fam").open("w") as fam:
        for iid in sample_ids:
            father = IDENT_A if iid == IDENT_B else "0"
            fam.write(f"{iid} {iid} {father} 0 2 -9\n")

    with prefix.with_suffix(".bed").open("wb") as bed:
        bed.write(b"\x6c\x1b\x01")  # magic + SNP-major
        for block in bed_blocks:
            bed.write(block)

    return Fixture(
        prefix=prefix,
        sample_ids=sample_ids,
        variant_ids=tuple(variant_ids),
        autosomal_calls=tuple(calls for chrom, _, calls in variants if chrom != "X"),
    )

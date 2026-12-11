#!/usr/bin/env python3
"""Generate synthetic PLINK + FASTA fixtures for reference-alignment oracle runs."""

from __future__ import annotations

import json
import struct
from pathlib import Path

# Reference: >1 / ACGTACGTACGTACGTACGT  (1-based positions)
# 1=A 2=C 3=G 4=T 5=A 6=C 7=G 8=T 9=A 10=C 11=G 12=T 13=A 14=C 15=G 16=T 17=A 18=C 19=G 20=T

SAMPLE_COUNT = 8
PLINK_MAGIC = bytes([0x6C, 0x1B, 0x01])


def set_plink_genotype(variant_bytes: bytearray, sample_idx: int, code: int) -> None:
    byte_idx = sample_idx // 4
    bit_offset = (sample_idx % 4) * 2
    mask = 0b11 << bit_offset
    variant_bytes[byte_idx] = (variant_bytes[byte_idx] & ~mask) | (code << bit_offset)


def write_bed(path: Path, variant_count: int, fill_fn) -> None:
    bytes_per_variant = (SAMPLE_COUNT + 3) // 4
    payload = bytearray([0xFF] * variant_count * bytes_per_variant)
    for v in range(variant_count):
        chunk = payload[v * bytes_per_variant : (v + 1) * bytes_per_variant]
        fill_fn(v, chunk)
    path.write_bytes(PLINK_MAGIC + bytes(payload))


def write_fam(path: Path) -> None:
    lines = [f"0\tsample_{i}\t0\t0\t0\t-9" for i in range(SAMPLE_COUNT)]
    path.write_text("\n".join(lines) + "\n")


def write_fasta(path: Path, chrom: str, sequence: str) -> None:
    path.write_text(f">{chrom}\n{sequence}\n")


def write_fai(path: Path, chrom: str, length: int, offset: int = 3, line_width: int | None = None) -> None:
    if line_width is None:
        line_width = length + 1
    path.write_text(f"{chrom}\t{length}\t{offset}\t{length}\t{line_width}\n")


def pattern_heavy_het(v: int, chunk: bytearray) -> None:
    for i in range(3):
        set_plink_genotype(chunk, i, 0b10)
    for i in range(3, 6):
        set_plink_genotype(chunk, i, 0b00)
    set_plink_genotype(chunk, 6, 0b11)
    set_plink_genotype(chunk, 7, 0b01)


def generate_snv_fixture(out_dir: Path) -> dict:
    fixture = out_dir / "snv"
    fixture.mkdir(parents=True, exist_ok=True)

    ref_seq = "ACGTACGTACGTACGTACGT"
    write_fasta(fixture / "ref.fa", "1", ref_seq)
    write_fai(fixture / "ref.fa.fai", "1", len(ref_seq))

    variants = [
        # pos, a1, a2, case
        (2, "T", "C", "Aligned"),
        (5, "A", "G", "Swapped"),
        (7, "T", "G", "Aligned"),
        (3, "C", "A", "Mismatch"),
        (4, "A", "T", "Ambiguous"),
        (6, "A,C", "G", "Multiallelic"),
        (8, "G", "A", "Mismatch"),
    ]

    bim_lines = []
    for pos, a1, a2, _case in variants:
        bim_lines.append(f"1\t1:{pos}:{a1}:{a2}\t0\t{pos}\t{a1}\t{a2}\n")
    (fixture / "input.bim").write_text("".join(bim_lines))
    write_fam(fixture / "input.fam")
    write_bed(fixture / "input.bed", len(variants), pattern_heavy_het)

    expected = {
        "fixture": "snv",
        "reference_sequence": ref_seq,
        "sample_count": SAMPLE_COUNT,
        "variants": [
            {"pos": pos, "a1": a1, "a2": a2, "case": case}
            for pos, a1, a2, case in variants
        ],
        "with_reference": {
            "total_kept": 3,
            "total_skipped": 4,
            "kept_by_status": {"Aligned": 2, "Swapped": 1},
            "skip_counts": {"Mismatch": 2, "Ambiguous": 1, "Multiallelic": 1},
            "kept_positions": [2, 5, 7],
        },
        "without_reference": {
            "total_kept": 7,
            "total_skipped": 0,
        },
    }
    (fixture / "expected.json").write_text(json.dumps(expected, indent=2) + "\n")
    return expected


def generate_indel_fixture(out_dir: Path) -> dict:
    fixture = out_dir / "indel"
    fixture.mkdir(parents=True, exist_ok=True)

    # pos 10-11 = GA; pos-10 alone = G (matches existing integration fixture)
    ref_seq = "ACGTACGTTGACCCCCCCCC"
    write_fasta(fixture / "ref.fa", "1", ref_seq)
    write_fai(fixture / "ref.fa.fai", "1", len(ref_seq))

    variants = [(10, "GA", "G", "Aligned")]
    pos, a1, a2, case = variants[0]
    (fixture / "input.bim").write_text(
        f"1\tv_indel:{pos}:{a1}:{a2}\t0\t{pos}\t{a1}\t{a2}\n"
    )
    write_fam(fixture / "input.fam")

    def fill(_v: int, chunk: bytearray) -> None:
        set_plink_genotype(chunk, 0, 0b00)

    write_bed(fixture / "input.bed", 1, fill)

    expected = {
        "fixture": "indel",
        "reference_sequence": ref_seq,
        "sample_count": SAMPLE_COUNT,
        "variants": [{"pos": pos, "a1": a1, "a2": a2, "case": case}],
        "with_reference": {
            "total_kept": 1,
            "total_skipped": 0,
            "kept_by_status": {"Aligned": 1},
            "skip_counts": {},
            "kept_positions": [10],
        },
    }
    (fixture / "expected.json").write_text(json.dumps(expected, indent=2) + "\n")
    return expected


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "fixtures",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    manifest = {
        "snv": generate_snv_fixture(args.out),
        "indel": generate_indel_fixture(args.out),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote fixtures under {args.out}")


if __name__ == "__main__":
    main()

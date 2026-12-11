"""Reading a ROAR dataset back without depending on the Python bindings.

The harness has to work against a freshly built CLI in a checkout where the
wheel may not be installed, so it reads the parquet directly. Genotypes are
stored as a serialized blob this module does not decode; what it needs — and all
it needs — is the row identity per variant, plus the per-sample calls, which the
CLI can be asked for by exporting to a format that is plain text.
"""

from __future__ import annotations

import json
import os

from .tools import require_success, run

VariantKey = tuple[str, int, str, str]


def dataset_metadata(dataset: str) -> dict:
    with open(os.path.join(dataset, "metadata.json"), encoding="utf-8") as handle:
        return json.load(handle)


def sample_ids(dataset: str) -> list[str]:
    return list(dataset_metadata(dataset).get("sample_ids", []))


def ingest_report(dataset: str) -> dict:
    path = os.path.join(dataset, "bgen_ingest_report.json")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def normalize_chrom(chrom: str) -> str:
    return chrom.removeprefix("chr")


def export_to_plink(empiroar: str, dataset: str, prefix: str) -> str | None:
    """Export a ROAR dataset to a PLINK1 triplet. Returns an error string on failure."""
    done = run(
        [
            empiroar,
            "convert",
            "--to",
            "plink",
            "--input",
            dataset,
            "-o",
            prefix,
        ]
    )
    return require_success(done, "empiroar convert --to plink")


def calls_from_plink_text(prefix: str) -> dict[VariantKey, list[str]]:
    """Per-variant calls from a PLINK1 triplet exported as text.

    Returns `{(chrom, pos, a1, a2): [call per sample]}` where a call is one of
    `hom_ref`, `het`, `hom_alt`, `missing`. Keys by locus and alleles rather than
    the BIM variant ID, because plink2 leaves that column as `.` for every row.
    """
    with open(f"{prefix}.fam", encoding="utf-8") as handle:
        sample_count = sum(1 for line in handle if line.strip())

    variants: list[VariantKey] = []
    with open(f"{prefix}.bim", encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) >= 6:
                variants.append(
                    (
                        normalize_chrom(fields[0]),
                        int(fields[3]),
                        fields[4],
                        fields[5],
                    )
                )

    with open(f"{prefix}.bed", "rb") as handle:
        magic = handle.read(3)
        if magic != b"\x6c\x1b\x01":
            raise ValueError(f"{prefix}.bed is not a variant-major PLINK1 bed file")
        body = handle.read()

    bytes_per_variant = (sample_count + 3) // 4
    # PLINK1 two-bit codes, which are NOT the same as PGEN's: 00 is hom-A1,
    # 01 is missing, 10 is het, 11 is hom-A2.
    decode = {0b00: "hom_alt", 0b01: "missing", 0b10: "het", 0b11: "hom_ref"}

    calls: dict[VariantKey, list[str]] = {}
    for index, variant in enumerate(variants):
        start = index * bytes_per_variant
        chunk = body[start : start + bytes_per_variant]
        if len(chunk) < bytes_per_variant:
            raise ValueError(f"{prefix}.bed is truncated at variant {variant}")
        row = []
        for sample in range(sample_count):
            byte = chunk[sample // 4]
            code = (byte >> ((sample % 4) * 2)) & 0b11
            row.append(decode[code])
        calls[variant] = row
    return calls


def first_call_mismatch(
    ours: dict[VariantKey, list[str]],
    theirs: dict[VariantKey, list[str]],
) -> str | None:
    """Return a one-line description of the first genotype disagreement, if any."""
    shared = sorted(set(ours) & set(theirs))
    if not shared:
        return (
            f"no shared variant keys (empiroar {len(ours)}, plink2 {len(theirs)}); "
            f"empiroar keys {sorted(ours)[:2]}…, plink2 keys {sorted(theirs)[:2]}…"
        )
    for key in shared:
        if ours[key] != theirs[key]:
            return f"{key}: empiroar {ours[key]} vs plink2 {theirs[key]}"
    return None


def alt_copies_from_plink(
    prefix: str, alt: str
) -> dict[tuple[str, int], list[int | None]]:
    """Each sample's copies of `alt` per locus, `None` where the call is missing.

    Reads `alt` by its label rather than by column: PLINK 1.9 orders a `.bim` by
    allele frequency, so A1 is not the ALT in general. A locus where `alt` is
    neither A1 nor A2 never observed it, so every call carries none.
    """
    with open(f"{prefix}.fam", encoding="utf-8") as handle:
        sample_count = sum(1 for line in handle if line.strip())
    with open(f"{prefix}.bim", encoding="utf-8") as handle:
        loci = [line.split() for line in handle if line.strip()]
    with open(f"{prefix}.bed", "rb") as handle:
        if handle.read(3) != b"\x6c\x1b\x01":
            raise ValueError(f"{prefix}.bed is not a variant-major PLINK1 bed file")
        body = handle.read()

    bytes_per_variant = (sample_count + 3) // 4
    a1_copies = {0b00: 2, 0b01: None, 0b10: 1, 0b11: 0}
    out: dict[tuple[str, int], list[int | None]] = {}
    for index, fields in enumerate(loci):
        a1, a2 = fields[4], fields[5]
        chunk = body[index * bytes_per_variant : (index + 1) * bytes_per_variant]
        row: list[int | None] = []
        for sample in range(sample_count):
            copies = a1_copies[(chunk[sample // 4] >> ((sample % 4) * 2)) & 0b11]
            if copies is None or a1 == alt:
                row.append(copies)
            elif a2 == alt:
                row.append(2 - copies)
            else:
                row.append(0)
        out[(normalize_chrom(fields[0]), int(fields[3]))] = row
    return out

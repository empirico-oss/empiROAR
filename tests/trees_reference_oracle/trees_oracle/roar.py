"""Reading a ROAR dataset back, and reducing two of them to a comparable form.

The BGEN oracle reads ROAR by asking the CLI to export a PLINK triplet, because
its cohorts are small and PLINK is a format plink2 also reads. That indirection
is wrong here: both sides of this comparison are ROAR, so an export would put
the *same* writer in front of both and any disagreement it flattened would go
unseen. This module therefore opens the parquet directly and decodes the stored
roaring bitmaps itself.

The genotype blob is three little-endian `u32` lengths followed by three
bitmaps in the Roaring "portable" serialization -- hets, encoded homozygotes,
missings -- as `PortableGenotypeSerializer` writes them. The second slot is
the encoded-allele homozygote bitmap (`encoded_homs`); on a minor-allele-encoded
row that is not always ALT/ALT. The decoder below is written from the portable
format specification rather than ported from the Rust, so a misunderstanding of
the container framing does not cancel out.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass

import pyarrow.parquet as pq

# Roaring portable serialization constants.
_SERIAL_COOKIE_NO_RUNCONTAINER = 12346
_SERIAL_COOKIE = 12347
_NO_OFFSET_THRESHOLD = 4
_ARRAY_CONTAINER_MAX = 4096

# `GENETIC_ENTITY_ID_COLUMN` in `empiroar-genotype-io`.
_ID_COLUMN = "genetic_entity_id"

VariantKey = tuple[str, int, str, str]


def decode_roaring_portable(data: bytes) -> frozenset[int]:
    """The integers in one bitmap serialized in the Roaring portable format."""
    if len(data) < 8:
        raise ValueError(f"roaring bitmap is {len(data)} bytes, too short for a header")
    (cookie,) = struct.unpack_from("<I", data, 0)
    offset = 4
    if cookie == _SERIAL_COOKIE_NO_RUNCONTAINER:
        (container_count,) = struct.unpack_from("<I", data, offset)
        offset += 4
        run_flags = b""
    elif cookie & 0xFFFF == _SERIAL_COOKIE:
        container_count = (cookie >> 16) + 1
        flag_bytes = (container_count + 7) // 8
        run_flags = data[offset : offset + flag_bytes]
        offset += flag_bytes
    else:
        raise ValueError(f"unrecognised roaring cookie {cookie}")

    keys: list[int] = []
    cardinalities: list[int] = []
    for _ in range(container_count):
        key, card_minus_one = struct.unpack_from("<HH", data, offset)
        offset += 4
        keys.append(key)
        cardinalities.append(card_minus_one + 1)

    # The offset table is omitted only for a run-bearing bitmap small enough that
    # seeking past it saves nothing.
    if not run_flags or container_count >= _NO_OFFSET_THRESHOLD:
        offset += 4 * container_count

    values: set[int] = set()
    for index in range(container_count):
        high = keys[index] << 16
        is_run = bool(run_flags and run_flags[index // 8] >> (index % 8) & 1)
        if is_run:
            (run_count,) = struct.unpack_from("<H", data, offset)
            offset += 2
            for _ in range(run_count):
                start, length = struct.unpack_from("<HH", data, offset)
                offset += 4
                values.update(
                    high | value for value in range(start, start + length + 1)
                )
        elif cardinalities[index] <= _ARRAY_CONTAINER_MAX:
            count = cardinalities[index]
            for low in struct.unpack_from(f"<{count}H", data, offset):
                values.add(high | low)
            offset += 2 * count
        else:
            for word_index in range(1024):
                (word,) = struct.unpack_from("<Q", data, offset)
                offset += 8
                while word:
                    bit = (word & -word).bit_length() - 1
                    values.add(high | (word_index * 64 + bit))
                    word &= word - 1
    return frozenset(values)


def decode_genotype_blob(
    blob: bytes,
) -> tuple[frozenset[int], frozenset[int], frozenset[int]]:
    """`(hets, encoded_homs, missings)` from one `genotypes` cell."""
    if len(blob) < 12:
        raise ValueError(
            f"genotype blob is {len(blob)} bytes, shorter than its own header"
        )
    hets_len, alt_homs_len, missings_len = struct.unpack_from("<III", blob, 0)
    cuts = [12, 12 + hets_len, 12 + hets_len + alt_homs_len]
    end = cuts[2] + missings_len
    if len(blob) < end:
        raise ValueError(f"genotype blob declares {end} bytes but carries {len(blob)}")
    return (
        decode_roaring_portable(blob[cuts[0] : cuts[1]]),
        decode_roaring_portable(blob[cuts[1] : cuts[2]]),
        decode_roaring_portable(blob[cuts[2] : end]),
    )


@dataclass(frozen=True)
class RoarVariant:
    """One stored row, with its bitmaps exactly as the file holds them."""

    chrom: str
    position: int
    ref: str
    alt: str
    variant_id: str
    encoded_allele_is_alt: bool
    encoded_allele_flip: bool
    hets: frozenset[int]
    encoded_homs: frozenset[int]
    missings: frozenset[int]

    def key(self) -> VariantKey:
        return (self.chrom, self.position, self.ref, self.alt)


@dataclass(frozen=True)
class AltCodedCalls:
    """A row's calls with `encoded_homs` meaning parquet-ALT homozygotes.

    The comparable form. See :func:`alt_coded` for why the stored bitmaps are
    not directly comparable.
    """

    hets: frozenset[int]
    encoded_homs: frozenset[int]
    missings: frozenset[int]


def alt_coded(variant: RoarVariant, sample_count: int) -> AltCodedCalls:
    """Undo the convert-time minor-allele encoding for one row.

    Both ingest paths run `MinorEncodingSource`, which stores the *minor*
    homozygotes in `encoded_homs` and records the decision in
    `encoded_allele_flip`. On a flipped row the bitmap therefore holds hom-REF
    samples and the hom-ALT set is the complement of the three stored bitmaps
    over the cohort. This mirrors `alt_coded_view_for_tier_a`.
    """
    if not variant.encoded_allele_is_alt:
        raise ValueError(
            f"{variant.variant_id} is stored with encoded_allele_is_alt=false; no path in "
            "this oracle supplies a reference, so no row should be reference-swapped"
        )
    if not variant.encoded_allele_flip:
        return AltCodedCalls(variant.hets, variant.encoded_homs, variant.missings)
    called = variant.hets | variant.encoded_homs | variant.missings
    complement = frozenset(range(sample_count)) - called
    return AltCodedCalls(variant.hets, complement, variant.missings)


@dataclass(frozen=True)
class RoarDataset:
    sample_ids: list[str]
    variants: list[RoarVariant]
    #: `metadata.json`'s coding claims. `alt_coded` is only a correct
    #: normalisation while `minor_allele_encoded` holds, so the claim is carried
    #: alongside the rows rather than assumed.
    minor_allele_encoded: bool
    reference_used: bool
    roar_format_version: int
    declared_variant_count: int

    def by_key(self) -> dict[VariantKey, RoarVariant]:
        keyed: dict[VariantKey, RoarVariant] = {}
        for variant in self.variants:
            if variant.key() in keyed:
                raise ValueError(
                    f"duplicate variant key {variant.key()} in one dataset"
                )
            keyed[variant.key()] = variant
        return keyed


def read_dataset(path: str) -> RoarDataset:
    """Open a Hive-partitioned ROAR dataset and decode every row.

    Rows come back in **stored order**, not sorted. Two reasons, and the second
    is the one that would be easy to get wrong: the collision-heavy family pairs
    the two datasets by site order and a sort keyed on position would scramble
    the rows of sites that share one; and re-sorting here would make the
    collision-free family's ascending-position check an assertion about this
    function rather than about what the writers emitted.
    """
    with open(os.path.join(path, "metadata.json"), encoding="utf-8") as handle:
        metadata = json.load(handle)
    sample_ids = list(metadata.get("sample_ids", []))

    variants: list[RoarVariant] = []
    for chrom_dir in sorted(os.listdir(path)):
        if not chrom_dir.startswith("chrom="):
            continue
        chrom = chrom_dir.removeprefix("chrom=")
        directory = os.path.join(path, chrom_dir)
        parts = [name for name in os.listdir(directory) if name.endswith(".parquet")]
        for part in sorted(parts, key=_part_index):
            variants.extend(_read_part(os.path.join(directory, part), chrom))
    return RoarDataset(
        sample_ids=sample_ids,
        variants=variants,
        minor_allele_encoded=bool(metadata.get("minor_allele_encoded", False)),
        reference_used=bool(metadata.get("reference_used", True)),
        roar_format_version=int(metadata.get("roar_format_version", -1)),
        declared_variant_count=int(metadata.get("total_entity_count", -1)),
    )


def _part_index(name: str) -> int:
    """`part-10.parquet` after `part-9.parquet`, which a name sort reverses.

    The writer does not zero-pad, and the parts are in write order, which is the
    row order the readers emitted.
    """
    stem = name.removesuffix(".parquet")
    _, _, index = stem.rpartition("-")
    if not index.isdigit():
        raise ValueError(f"part file {name!r} does not carry an index")
    return int(index)


def _read_part(path: str, chrom: str) -> list[RoarVariant]:
    table = pq.read_table(path)
    columns = {name: table.column(name).to_pylist() for name in table.schema.names}
    rows: list[RoarVariant] = []
    for index in range(table.num_rows):
        hets, encoded_homs, missings = decode_genotype_blob(columns["genotypes"][index])
        rows.append(
            RoarVariant(
                chrom=columns.get("chrom", [chrom] * table.num_rows)[index],
                position=int(columns["pos"][index]),
                ref=columns["ref"][index],
                alt=columns["alt"][index],
                variant_id=columns[_ID_COLUMN][index],
                encoded_allele_is_alt=bool(columns["encoded_allele_is_alt"][index]),
                encoded_allele_flip=bool(columns["encoded_allele_flip"][index]),
                hets=hets,
                encoded_homs=encoded_homs,
                missings=missings,
            )
        )
    return rows

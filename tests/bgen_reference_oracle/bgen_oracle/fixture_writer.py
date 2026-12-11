"""Hand-built layout-2 BGEN bytes for oracle fixtures.

plink2 v2.0.0-a.7.4 on arm64 writes truncated `bgen-1.2` (zlib) files, so zlib
fixtures are assembled here from the specification instead — the same approach as
`crates/empiroar-bgen/tests/bgen/fixture.rs`.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field


def one(bits: int) -> int:
    return (1 << bits) - 1 if bits < 32 else 0xFFFF_FFFF


@dataclass
class SampleProbabilities:
    ploidy: int
    missing: bool
    values: list[int]

    @classmethod
    def diploid(cls, values: tuple[int, int]) -> SampleProbabilities:
        return cls(ploidy=2, missing=False, values=list(values))

    @classmethod
    def diploid_missing(cls) -> SampleProbabilities:
        return cls(ploidy=2, missing=True, values=[0, 0])


@dataclass
class FixtureVariant:
    chrom: str
    pos: int
    variant_id: str
    rsid: str
    alleles: list[str]
    bits: int = 8
    phased: bool = False
    samples: list[SampleProbabilities] = field(default_factory=list)


@dataclass
class BgenFixture:
    samples: list[str]
    layout: int = 2
    compression: int = 1  # 0 none, 1 zlib, 2 zstd
    embed_samples: bool = True
    variants: list[FixtureVariant] = field(default_factory=list)

    def build(self) -> bytes:
        sample_count = len(self.samples)
        sample_block = b""
        if self.embed_samples:
            body = bytearray()
            body.extend(struct.pack("<I", sample_count))
            for sample_id in self.samples:
                encoded = sample_id.encode()
                body.extend(struct.pack("<H", len(encoded)))
                body.extend(encoded)
            sample_block = struct.pack("<I", 4 + len(body)) + bytes(body)

        header_len = 20
        offset = header_len + len(sample_block)
        flags = self.compression | (self.layout << 2)
        if self.embed_samples:
            flags |= 1 << 31

        out = bytearray()
        out.extend(struct.pack("<I", offset))
        out.extend(struct.pack("<I", header_len))
        out.extend(struct.pack("<I", len(self.variants)))
        out.extend(struct.pack("<I", sample_count))
        out.extend(b"bgen")
        out.extend(struct.pack("<I", flags))
        out.extend(sample_block)

        for variant in self.variants:
            self._append_variant(out, variant, sample_count)
        return bytes(out)

    def _append_variant(
        self, out: bytearray, variant: FixtureVariant, sample_count: int
    ) -> None:
        self._push_short(out, variant.variant_id)
        self._push_short(out, variant.rsid)
        self._push_short(out, variant.chrom)
        out.extend(struct.pack("<I", variant.pos))
        out.extend(struct.pack("<H", len(variant.alleles)))
        for allele in variant.alleles:
            encoded = allele.encode()
            out.extend(struct.pack("<I", len(encoded)))
            out.extend(encoded)

        payload = self._layout2_payload(variant, sample_count)
        if self.compression == 0:
            out.extend(struct.pack("<I", len(payload)))
            out.extend(payload)
            return

        if self.compression != 1:
            raise ValueError("oracle fixtures only use zlib (compression=1)")
        compressed = zlib.compress(payload)

        out.extend(struct.pack("<I", len(compressed) + 4))
        out.extend(struct.pack("<I", len(payload)))
        out.extend(compressed)

    def _layout2_payload(self, variant: FixtureVariant, sample_count: int) -> bytes:
        payload = bytearray()
        payload.extend(struct.pack("<I", sample_count))
        payload.extend(struct.pack("<H", len(variant.alleles)))
        ploidies = [sample.ploidy for sample in variant.samples]
        payload.append(min(ploidies))
        payload.append(max(ploidies))
        for sample in variant.samples:
            payload.append(sample.ploidy | (0x80 if sample.missing else 0))
        payload.append(int(variant.phased))
        payload.append(variant.bits)

        writer = _BitWriter(payload)
        for sample in variant.samples:
            for value in sample.values:
                writer.write(value, variant.bits)
        writer.finish()
        return bytes(payload)

    @staticmethod
    def _push_short(out: bytearray, value: str) -> None:
        encoded = value.encode()
        out.extend(struct.pack("<H", len(encoded)))
        out.extend(encoded)


class _BitWriter:
    def __init__(self, out: bytearray) -> None:
        self._out = out
        self._accumulator = 0
        self._held = 0

    def write(self, value: int, bits: int) -> None:
        self._accumulator |= value << self._held
        self._held += bits
        while self._held >= 8:
            self._out.append(self._accumulator & 0xFF)
            self._accumulator >>= 8
            self._held -= 8

    def finish(self) -> None:
        if self._held:
            self._out.append(self._accumulator & 0xFF)


def stored_prob_count(ploidy: int, allele_count: int) -> int:
    """Unphased stored probabilities: C(ploidy + alleles - 1, alleles - 1) - 1."""
    from math import comb

    k = allele_count - 1
    return comb(ploidy + k, k) - 1


def missing_probabilities(allele_count: int) -> SampleProbabilities:
    return SampleProbabilities(
        ploidy=2,
        missing=True,
        values=[0] * stored_prob_count(2, allele_count),
    )


def gt_to_probabilities(gt: str, allele_count: int, bits: int) -> SampleProbabilities:
    """Map a VCF GT to a hard-call probability vector for layout-2 export."""
    if gt in {".", "./.", ".|."}:
        return missing_probabilities(allele_count)

    parts = gt.replace("|", "/").split("/")
    if len(parts) != 2 or any(part == "." for part in parts):
        return missing_probabilities(allele_count)

    full = one(bits)
    indices = [int(part) for part in parts]
    if any(index >= allele_count for index in indices):
        return missing_probabilities(allele_count)

    if allele_count == 2:
        if indices == [0, 0]:
            return SampleProbabilities.diploid((full, 0))
        if sorted(indices) == [0, 1]:
            return SampleProbabilities.diploid((0, full))
        if indices == [1, 1]:
            return SampleProbabilities.diploid((0, 0))
        return missing_probabilities(allele_count)

    # Triallelic diploid: five stored probabilities in colex order; (2,2) is inferred.
    values = [0] * stored_prob_count(2, allele_count)
    key = tuple(sorted(indices))
    mapping: dict[tuple[int, int], int | None] = {
        (0, 0): 0,
        (0, 1): 1,
        (1, 1): 2,
        (0, 2): 3,
        (1, 2): 4,
        (2, 2): None,
    }
    slot = mapping.get(key)
    if slot is None:
        if key == (2, 2):
            return SampleProbabilities(ploidy=2, missing=False, values=values)
        return missing_probabilities(allele_count)
    values[slot] = full
    return SampleProbabilities(ploidy=2, missing=False, values=values)


def fixture_from_vcf_rows(
    samples: list[str],
    rows: list[tuple[str, int, str, str, list[str]]],
    *,
    bits: int = 8,
    compression: int = 1,
    embed_samples: bool = True,
) -> BgenFixture:
    fixture = BgenFixture(
        samples=samples,
        compression=compression,
        embed_samples=embed_samples,
    )
    for chrom, pos, ref, alt_field, calls in rows:
        alleles = [ref, *alt_field.split(",")]
        variant_samples = [gt_to_probabilities(gt, len(alleles), bits) for gt in calls]
        fixture.variants.append(
            FixtureVariant(
                chrom=chrom.removeprefix("chr"),
                pos=pos,
                variant_id=".",
                rsid=".",
                alleles=alleles,
                bits=bits,
                samples=variant_samples,
            )
        )
    return fixture

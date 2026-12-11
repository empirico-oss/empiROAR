"""Synthetic cohorts written as VCF and as a PLINK 1 fileset.

The generator decides every genotype itself, so a fixture carries no
assumption about what either implementation does with it. What it is shaped to
reach is listed on `CohortSpec`; the allele shapes cover every class
`hl.sample_qc` counts except `*`, which `convert --from vcf` refuses.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

TRANSITIONS = {"A": "G", "G": "A", "C": "T", "T": "C"}
BASES = "ACGT"


@dataclass(frozen=True)
class CohortSpec:
    """How to draw one cohort.

    `high_alt_fraction` is the share of sites whose ALT frequency is above one
    half; after minor-allele encoding those rows are stored complemented, which
    is the arithmetic path of the kernel rather than the bitmap one.
    `rare_fraction` drives `n_singleton`. `max_alts` above one writes
    multiallelic records, which convert splits and Hail needs
    `split_multi_hts` for.
    """

    n_samples: int
    n_variants: int
    chromosomes: tuple[str, ...]
    seed: int
    missing_rates: tuple[float, ...] = (0.0, 0.02, 0.1)
    high_alt_fraction: float = 0.3
    rare_fraction: float = 0.3
    max_alts: int = 1


@dataclass(frozen=True)
class Site:
    chrom: str
    pos: int
    ref: str
    alts: tuple[str, ...]
    #: One entry per sample: `None` for a missing call, else the two allele indices.
    calls: tuple[tuple[int, int] | None, ...]


def sample_ids(n: int) -> list[str]:
    return [f"S{index:04d}" for index in range(n)]


def _random_seq(rng: random.Random, length: int) -> str:
    return "".join(rng.choice(BASES) for _ in range(length))


def _alt_for(rng: random.Random, ref: str, shape: str) -> str:
    if shape == "transition":
        return TRANSITIONS[ref[0]]
    if shape == "transversion":
        return rng.choice([b for b in BASES if b not in (ref[0], TRANSITIONS[ref[0]])])
    if shape == "insertion":
        return ref[0] + _random_seq(rng, rng.randint(1, 4))
    if shape == "mnp":
        return "".join(rng.choice([b for b in BASES if b != base]) for base in ref)
    if shape == "one_mismatch":
        # Equal length with a single differing base: Hail calls this a SNP.
        at = rng.randrange(len(ref))
        swapped = rng.choice([b for b in BASES if b != ref[at]])
        return ref[:at] + swapped + ref[at + 1 :]
    raise ValueError(shape)


def _draw_alleles(rng: random.Random, n_alts: int) -> tuple[str, tuple[str, ...]]:
    """A REF and `n_alts` distinct ALTs, each ALT an independently chosen shape."""
    shapes = (
        "transition",
        "transversion",
        "insertion",
        "deletion",
        "mnp",
        "one_mismatch",
        "complex",
    )
    while True:
        shape = rng.choice(shapes)
        if shape == "deletion":
            ref = _random_seq(rng, rng.randint(2, 5))
        elif shape in ("mnp", "one_mismatch"):
            ref = _random_seq(rng, rng.randint(2, 3))
        elif shape == "complex":
            ref = _random_seq(rng, rng.randint(2, 4))
        else:
            ref = rng.choice(BASES)
        alts: list[str] = []
        for _ in range(n_alts):
            alt_shape = shape if not alts else rng.choice(shapes)
            if alt_shape == "deletion":
                alt = ref[0] if len(ref) > 1 else None
            elif alt_shape == "complex":
                # Neither a prefix/suffix of REF nor the same length: Hail's
                # Complex class, which `sample_qc` counts nowhere.
                alt = _random_seq(rng, len(ref) + 1)
                alt = alt if alt[0] != ref[0] and alt[-1] != ref[-1] else None
            elif (
                alt_shape in ("mnp", "one_mismatch")
                and len(ref) < 2
                or (
                    alt_shape in ("transition", "transversion", "insertion")
                    and len(ref) > 1
                )
            ):
                alt = None
            else:
                alt = _alt_for(rng, ref, alt_shape)
            if alt is not None and alt != ref and alt not in alts:
                alts.append(alt)
        if len(alts) == n_alts:
            return ref, tuple(alts)


def _alt_frequencies(rng: random.Random, spec: CohortSpec, n_alts: int) -> list[float]:
    roll = rng.random()
    if roll < spec.rare_fraction:
        total = rng.uniform(0.2, 2.5) / (2 * spec.n_samples)
    elif roll < spec.rare_fraction + spec.high_alt_fraction:
        total = rng.uniform(0.55, 0.99)
    else:
        total = rng.uniform(0.03, 0.5)
    weights = [rng.random() + 0.05 for _ in range(n_alts)]
    scale = total / sum(weights)
    return [w * scale for w in weights]


def generate(spec: CohortSpec) -> list[Site]:
    rng = random.Random(spec.seed)
    per_chrom = [spec.n_variants // len(spec.chromosomes)] * len(spec.chromosomes)
    per_chrom[0] += spec.n_variants - sum(per_chrom)
    sites: list[Site] = []
    for chrom, count in zip(spec.chromosomes, per_chrom):
        pos = 10_000
        for _ in range(count):
            pos += rng.randint(8, 40)
            n_alts = (
                1
                if spec.max_alts == 1 or rng.random() < 0.6
                else rng.randint(2, spec.max_alts)
            )
            ref, alts = _draw_alleles(rng, n_alts)
            freqs = _alt_frequencies(rng, spec, n_alts)
            cumulative = []
            running = 0.0
            for f in freqs:
                running += f
                cumulative.append(running)
            missing = rng.choice(spec.missing_rates)

            def allele() -> int:
                u = rng.random()
                for index, edge in enumerate(cumulative):
                    if u < edge:
                        return index + 1
                return 0

            calls: list[tuple[int, int] | None] = []
            for _ in range(spec.n_samples):
                if rng.random() < missing:
                    calls.append(None)
                else:
                    calls.append(tuple(sorted((allele(), allele()))))  # type: ignore[arg-type]
            sites.append(Site(chrom, pos, ref, alts, tuple(calls)))
            pos += len(ref)
    return sites


def write_vcf(path: str, sites: list[Site], samples: list[str]) -> None:
    chroms = list(dict.fromkeys(site.chrom for site in sites))
    with open(path, "w") as out:
        out.write("##fileformat=VCFv4.2\n")
        out.writelines(f"##contig=<ID={chrom},length=248956422>\n" for chrom in chroms)
        out.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        out.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t")
        out.write("\t".join(samples) + "\n")
        for site in sites:
            gts = [
                "./." if call is None else f"{call[0]}/{call[1]}" for call in site.calls
            ]
            out.write(
                f"{site.chrom}\t{site.pos}\t.\t{site.ref}\t{','.join(site.alts)}\t.\t.\t.\tGT\t"
            )
            out.write("\t".join(gts) + "\n")


def write_plink(prefix: str, sites: list[Site], samples: list[str]) -> None:
    """Biallelic sites only, A1 = ALT and A2 = REF.

    BED two-bit codes, per sample: `00` A1/A1, `01` missing, `10` A1/A2,
    `11` A2/A2.
    """
    if any(len(site.alts) != 1 for site in sites):
        raise ValueError("a PLINK 1 fileset holds biallelic sites only")
    with open(prefix + ".fam", "w") as fam:
        fam.writelines(f"{sample}\t{sample}\t0\t0\t0\t-9\n" for sample in samples)
    with open(prefix + ".bim", "w") as bim:
        for site in sites:
            name = f"{site.chrom}:{site.pos}:{site.ref}:{site.alts[0]}"
            bim.write(
                f"{site.chrom}\t{name}\t0\t{site.pos}\t{site.alts[0]}\t{site.ref}\n"
            )
    codes = {None: 0b01, 0: 0b11, 1: 0b10, 2: 0b00}
    with open(prefix + ".bed", "wb") as bed:
        bed.write(bytes([0x6C, 0x1B, 0x01]))
        for site in sites:
            packed = bytearray((len(samples) + 3) // 4)
            for index, call in enumerate(site.calls):
                code = codes[None if call is None else call[0] + call[1]]
                packed[index // 4] |= code << (2 * (index % 4))
            bed.write(bytes(packed))


def write_sample_file(path: str, ids: list[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as out:
        out.write("\n".join(ids) + "\n")

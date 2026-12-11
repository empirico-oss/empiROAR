"""Synthetic cohorts, shaped so plink2 chooses the encodings we need tested.

# Why the data looks like this

A reader can be self-consistent and still wrong, and the ways it can be wrong
are all invisible on tidy data:

- **Missing calls, at realistic rates and unevenly spread.** A difflist that
  drops an entry, or an LD patch that lands on the neighbouring sample, changes
  nothing observable when every neighbour holds the same call. Missingness is
  also the one class that a hard-call pipeline is most tempted to quietly
  normalise away, and `--pgen-diff` ignores missing-versus-called differences
  unless asked not to. Every case here carries missing calls, a few carry many,
  and one variant per cohort is entirely missing.
- **Rare variants**, so plink2 emits difflist records rather than raw ones.
- **Neighbouring correlated variants that differ in their missing calls**, so
  plink2 emits LD-compressed records whose patches include missingness in both
  directions.
- **All four call classes in every cohort.** Both known inversion traps — ROAR's
  storage orientation and the PLINK 1 versus PGEN two-bit tables — swap hom-REF
  with hom-ALT and leave het and missing alone, so a check over homozygotes
  alone passes with either bug present.

The generator is seeded, so a failure is reproducible from the case name alone.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class Cohort:
    """One synthetic dataset, before plink2 has seen it."""

    name: str
    samples: list[str]
    #: One entry per variant: (chrom, pos, [GT per sample]).
    variants: list[tuple[str, int, list[str]]]

    def write_vcf(self, path: str) -> None:
        lines = [
            "##fileformat=VCFv4.2",
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        ]
        for chrom in sorted({chrom for chrom, _, _ in self.variants}):
            lines.append(f"##contig=<ID={chrom},length=250000000>")
        lines.append(
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
            + "\t".join(self.samples)
        )
        for chrom, pos, gts in self.variants:
            lines.append(
                f"{chrom}\t{pos}\t{chrom}:{pos}:A:G\tA\tG\t.\t.\t.\tGT\t" + "\t".join(gts)
            )
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")

    def expected_calls(self) -> dict[tuple[str, int], str]:
        """The truth, keyed by locus, as `0/1/2/.` per sample."""
        table = {"0/0": "0", "0/1": "1", "1/0": "1", "1/1": "2", "./.": "."}
        return {
            (chrom, pos): "".join(table[gt] for gt in gts)
            for chrom, pos, gts in self.variants
        }

    def missing_rate(self) -> float:
        total = sum(len(gts) for _, _, gts in self.variants)
        missing = sum(gt == "./." for _, _, gts in self.variants for gt in gts)
        return missing / total if total else 0.0


def _common(rng: random.Random, n: int, missing_rate: float) -> list[str]:
    out = []
    for sample in range(n):
        # A handful of samples underperform across the board, as in a real
        # cohort where a few arrays are bad.
        chronic = sample % 29 == 5
        rate = missing_rate * (6 if chronic else 1)
        if rng.random() < rate:
            out.append("./.")
        else:
            out.append(rng.choices(["0/0", "0/1", "1/1"], weights=[70, 24, 6])[0])
    return out


def _rare(rng: random.Random, n: int, missing_rate: float) -> list[str]:
    """A handful of carriers: this is what makes plink2 write a difflist."""
    out = ["0/0"] * n
    for index in rng.sample(range(n), rng.randint(1, 5)):
        out[index] = rng.choice(["0/1", "1/1"])
    for index in rng.sample(range(n), max(1, int(n * missing_rate))):
        out[index] = "./."
    return out


def _rare_spectrum(rng: random.Random, n: int, missing_rate: float) -> list[str]:
    """A handful of carriers out of many samples, as most real variants are.

    Distinct from `_rare` in taking the carrier count from a decaying draw
    rather than a flat 1-5, so the cohort spans singletons through low-frequency
    variants instead of clustering at one sparsity. Record size is a function of
    exactly that count, so a fixture that only held singletons would measure one
    point on the curve and call it the encoder's behaviour.
    """
    out = ["0/0"] * n
    carriers = min(n, int(1 + (rng.paretovariate(1.4) - 1) * n / 100))
    for index in rng.sample(range(n), carriers):
        out[index] = "0/1" if rng.random() < 0.92 else "1/1"
    for index in rng.sample(range(n), max(1, int(n * missing_rate))):
        out[index] = "./."
    return out


def _correlated(rng: random.Random, previous: list[str]) -> list[str]:
    """Almost the previous variant: this is what makes plink2 write an LD record.

    The differences deliberately include calls appearing *and* disappearing from
    the missing class, which is the patch an encoder is most likely to mishandle.
    """
    out = list(previous)
    for index in rng.sample(range(len(out)), rng.randint(1, 4)):
        out[index] = rng.choice(["0/0", "0/1", "1/1", "./."])
    return out


def _ensure_all_classes(gts: list[str]) -> list[str]:
    """Force all four classes into a variant that happens to lack one."""
    for index, gt in enumerate(["0/0", "0/1", "1/1", "./."]):
        if index < len(gts):
            gts[index] = gt
    return gts


def build(name: str, seed: int, samples: int, variants: int, missing_rate: float) -> Cohort:
    rng = random.Random(seed)
    ids = [f"S{i:04d}" for i in range(samples)]
    rows: list[tuple[str, int, list[str]]] = []
    previous: list[str] | None = None

    for index in range(variants):
        chrom = "1" if index < variants * 2 // 3 else "2"
        pos = 10_000 + index * 37
        kind = index % 4
        if kind == 0 or previous is None:
            gts = _common(rng, samples, missing_rate)
        elif kind == 1:
            gts = _rare(rng, samples, missing_rate)
        elif kind == 2:
            gts = _correlated(rng, previous)
        else:
            # Missing-heavy: the shape a failed plate produces.
            gts = _common(rng, samples, min(0.6, missing_rate * 8))
        previous = gts
        rows.append((chrom, pos, _ensure_all_classes(list(gts))))

    # One variant nobody called at all. Real, and the one most likely to be
    # dropped or mis-encoded.
    rows.append(("2", 10_000 + variants * 37 + 1000, ["./."] * samples))

    return Cohort(name=name, samples=ids, variants=rows)


def build_size_cohort(
    name: str, seed: int, samples: int, variants: int, missing_rate: float
) -> Cohort:
    """A cohort shaped like real genotype data, for measuring bytes rather than calls.

    The correctness cohorts above are deliberately tiny, which makes them useless
    for size: at 24 samples by 41 variants the header and the companions dwarf
    the records, so a ratio against plink2 measures header layout rather than the
    record encoder. This one is large enough for the records to dominate, and its
    allele-frequency spectrum is skewed rare the way a biobank's is, because that
    skew is the entire reason a compressed PGEN is smaller than a `.bed`.

    Emitted in canonical order -- chromosome then position, the order
    `run_export` writes -- so a size comparison isolates the encoder. Variant
    order sets which variants are adjacent, adjacency is what LD compression
    exploits, and a fixture in some other order would charge the encoder for a
    reordering it did not choose.
    """
    rng = random.Random(seed)
    ids = [f"S{i:04d}" for i in range(samples)]
    rows: list[tuple[str, int, list[str]]] = []
    previous: list[str] | None = None

    for index in range(variants):
        chrom = "1" if index < variants * 2 // 3 else "2"
        pos = 10_000 + index * 37
        draw = rng.random()
        if previous is not None and draw < 0.10:
            gts = _correlated(rng, previous)
        elif draw < 0.25:
            gts = _common(rng, samples, missing_rate)
        elif draw < 0.30:
            gts = _common(rng, samples, min(0.6, missing_rate * 8))
        else:
            gts = _rare_spectrum(rng, samples, missing_rate)
        previous = gts
        rows.append((chrom, pos, gts))

    return Cohort(name=name, samples=ids, variants=rows)


#: The cohorts every case is built from.
COHORTS = {
    "small": lambda: build("small", seed=11, samples=24, variants=40, missing_rate=0.06),
    "wide": lambda: build("wide", seed=29, samples=400, variants=60, missing_rate=0.05),
    "missing_heavy": lambda: build(
        "missing_heavy", seed=47, samples=60, variants=40, missing_rate=0.30
    ),
    "size": lambda: build_size_cohort(
        "size", seed=101, samples=1000, variants=2000, missing_rate=0.02
    ),
    # Above 1020 samples a raw record exceeds 255 bytes, so the header reserves
    # two bytes per record length instead of one. Every real cohort is on that
    # side of the line and none of the others are, which would leave the stride
    # that matters in production unread by plink2.
    "wide_records": lambda: build_size_cohort(
        "wide_records", seed=131, samples=1200, variants=400, missing_rate=0.02
    ),
}


def dosage_vcf(seed: int, samples: int, variants: int) -> str:
    """A `GT:DS` VCF shaped so plink2 writes dosage tracks behind LD-compressed records.

    Every third variant is its predecessor with a few dosages changed, which is
    what makes plink2 LD-compress a record against a base that carries a dosage
    track of its own: the case where reading the hard-call track alone depends
    on skipping the previous record's dosage bytes by length. Dosages sit on,
    near and between whole genotypes, and some are missing, so the hard-call
    track carries all four classes and the dosage track holds values the hard
    calls cannot.
    """
    rng = random.Random(seed)
    ids = [f"S{i:04d}" for i in range(samples)]
    lines = [
        "##fileformat=VCFv4.2",
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        '##FORMAT=<ID=DS,Number=1,Type=Float,Description="Dosage">',
        "##contig=<ID=1,length=250000000>",
        "##contig=<ID=2,length=250000000>",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(ids),
    ]
    previous: list[float | None] | None = None
    for index in range(variants):
        if previous is not None and index % 3 == 1:
            dosages = list(previous)
            for sample in rng.sample(range(samples), 3):
                dosages[sample] = rng.choice([0.0, 1.0, 2.0, 0.5, None])
        else:
            dosages = [_dosage(rng) for _ in range(samples)]
        dosages[:4] = [0.0, 1.0, 2.0, None]
        previous = dosages
        chrom = "1" if index < variants * 2 // 3 else "2"
        pos = 10_000 + index * 37
        fields = "\t".join(_gt_ds(dosage) for dosage in dosages)
        lines.append(
            f"{chrom}\t{pos}\t{chrom}:{pos}:A:G\tA\tG\t.\t.\t.\tGT:DS\t{fields}"
        )
    return "\n".join(lines) + "\n"


def _dosage(rng: random.Random) -> float | None:
    draw = rng.random()
    if draw < 0.03:
        return None
    if draw < 0.75:
        return 0.0 if rng.random() < 0.7 else round(rng.uniform(0.0, 0.3), 3)
    if draw < 0.95:
        return 1.0 if rng.random() < 0.6 else round(rng.uniform(0.7, 1.3), 3)
    return round(rng.uniform(1.7, 2.0), 3)


def _gt_ds(dosage: float | None) -> str:
    if dosage is None:
        return "./.:."
    gt = "0/0" if dosage < 0.5 else "0/1" if dosage < 1.5 else "1/1"
    return f"{gt}:{dosage}"


def dosage_cohort() -> str:
    """The `--hard-calls file` equality case: wide enough that plink2 compresses
    records, small enough to run in seconds."""
    return dosage_vcf(seed=211, samples=200, variants=120)


#: A VCF carrying per-sample dosages, so `plink2 --make-pgen` writes a dosage
#: track. Ingesting the result without `--hard-calls` must be refused.
DOSAGE_VCF = """##fileformat=VCFv4.2
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
##FORMAT=<ID=DS,Number=1,Type=Float,Description="Dosage">
##contig=<ID=1,length=1000000>
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\tS2\tS3
1\t100\tv1\tA\tG\t.\t.\t.\tGT:DS\t0/0:0.1\t0/1:0.9\t1/1:1.8\t./.:.
1\t200\tv2\tA\tG\t.\t.\t.\tGT:DS\t0/1:1.1\t1/1:1.7\t0/0:0.2\t0/1:0.8
"""

#: A VCF with phased heterozygous calls, so `plink2 --make-pgen` writes a
#: hard-call phase track.
PHASED_VCF = """##fileformat=VCFv4.2
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
##contig=<ID=1,length=1000000>
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\tS2\tS3
1\t100\tv1\tA\tG\t.\t.\t.\tGT\t0|1\t1|0\t1/1\t./.
1\t200\tv2\tA\tG\t.\t.\t.\tGT\t1|0\t0|1\t0/0\t0|1
"""

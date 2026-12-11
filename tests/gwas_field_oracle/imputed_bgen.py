"""Imputed BGEN cohort for the dosage versus hard-call comparison.

Each sample's planted ALT count ``g`` is observed as ``y = g + sigma * z`` with
``z`` standard normal. The stored probabilities are the posterior
``P(g | y)`` under the variant's Hardy-Weinberg prior, so they are calibrated
and their mean is the best dosage the file can offer. ``sigma`` is set per MAF
bin and is larger at lower MAF; the prior also pulls rare carriers toward
hom-ref, so uncertainty concentrates on carriers of rare variants.

Phenotypes are drawn from the planted counts, never from the probabilities.
Each causal variant explains ``q = c / (N + c)`` of phenotype variance, where
``c`` is the 1-df chi-square at ``SIGNIFICANCE_P``: with perfect genotypes its
noncentrality is ``c`` and its power is one half.

Only ``random.Random.random`` is drawn from, the one method whose stream
Python guarantees across versions.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from statistics import NormalDist

from bgen_reference_oracle.bgen_oracle.fixture_writer import (
    BgenFixture,
    FixtureVariant,
    SampleProbabilities,
    one,
)

SEED = 1171
N_SAMPLES = 2_000
CHROM = "1"
REF = "A"
ALT = "G"
PROBABILITY_BITS = 8
SIGNIFICANCE_P = 5e-8
HARD_CALL_MAX_DOSAGE_DISTANCE = 0.1
PHENOTYPES = ("q1", "q2", "q3", "q4", "q5")
VARIANTS_PER_BIN = 20
CAUSAL_PER_BIN_PER_PHENOTYPE = 2
PHENOTYPE_DECIMALS = 5


@dataclass(frozen=True)
class MafBin:
    label: str
    low: float
    high: float
    sigma: float


MAF_BINS = (
    MafBin("0.01-0.02", 0.01, 0.02, 0.40),
    MafBin("0.02-0.05", 0.02, 0.05, 0.35),
    MafBin("0.05-0.10", 0.05, 0.10, 0.30),
    MafBin("0.10-0.20", 0.10, 0.20, 0.25),
    MafBin("0.20-0.50", 0.20, 0.50, 0.20),
)


@dataclass(frozen=True)
class Variant:
    position: int
    maf: float
    maf_bin: MafBin
    causal_for: str | None
    true_beta: float
    genotypes: tuple[int, ...]
    # Stored (P(g=0), P(g=1)) in units of 1 / one(PROBABILITY_BITS);
    # P(g=2) is the remainder, as layout 2 infers it.
    probabilities: tuple[tuple[int, int], ...]

    @property
    def variant_id(self) -> str:
        return f"chr{CHROM}:{self.position}:{REF}:{ALT}"

    @property
    def bgen_id(self) -> str:
        return f"{CHROM}:{self.position}:{REF}:{ALT}"

    def dosages(self) -> tuple[float, ...]:
        full = one(PROBABILITY_BITS)
        return tuple(
            (p1 + 2 * (full - p0 - p1)) / full for p0, p1 in self.probabilities
        )

    def hard_calls(self) -> tuple[int | None, ...]:
        """Nearest integer to the expected ALT dosage, or None when it is farther than the threshold."""
        return tuple(
            round(dosage)
            if abs(dosage - round(dosage)) <= HARD_CALL_MAX_DOSAGE_DISTANCE
            else None
            for dosage in self.dosages()
        )

    def hard_call_missing(self) -> tuple[bool, ...]:
        return tuple(call is None for call in self.hard_calls())


@dataclass(frozen=True)
class ImputedCohort:
    sample_ids: tuple[str, ...]
    variants: tuple[Variant, ...]
    phenotypes: dict[str, tuple[float, ...]]


def causal_variance_explained() -> float:
    critical = NormalDist().inv_cdf(1.0 - SIGNIFICANCE_P / 2.0) ** 2
    return critical / (N_SAMPLES + critical)


def _standard_normal(rng: random.Random) -> float:
    u = rng.random()
    while u == 0.0:
        u = rng.random()
    return NormalDist().inv_cdf(u)


def _hardy_weinberg(maf: float) -> tuple[float, float, float]:
    return ((1.0 - maf) ** 2, 2.0 * maf * (1.0 - maf), maf**2)


def _draw_genotype(rng: random.Random, prior: tuple[float, float, float]) -> int:
    u = rng.random()
    if u < prior[0]:
        return 0
    if u < prior[0] + prior[1]:
        return 1
    return 2


def posterior(
    y: float, sigma: float, prior: tuple[float, float, float]
) -> tuple[float, float, float]:
    log_weights = [
        math.log(prior[g]) - (y - g) ** 2 / (2.0 * sigma**2) for g in range(3)
    ]
    peak = max(log_weights)
    weights = [math.exp(value - peak) for value in log_weights]
    total = sum(weights)
    return (weights[0] / total, weights[1] / total, weights[2] / total)


def quantize(probabilities: tuple[float, float, float]) -> tuple[int, int]:
    """Largest-remainder rounding onto integers that sum to ``one(bits)``."""
    full = one(PROBABILITY_BITS)
    scaled = [p * full for p in probabilities]
    stored = [math.floor(value) for value in scaled]
    shortfall = full - sum(stored)
    by_remainder = sorted(range(3), key=lambda g: (stored[g] - scaled[g], g))
    for g in by_remainder[:shortfall]:
        stored[g] += 1
    return stored[0], stored[1]


def _causal_for(index_in_bin: int) -> str | None:
    phenotype = index_in_bin // CAUSAL_PER_BIN_PER_PHENOTYPE
    return PHENOTYPES[phenotype] if phenotype < len(PHENOTYPES) else None


def _plant_variant(
    rng: random.Random, maf_bin: MafBin, position: int, index_in_bin: int, q: float
) -> Variant:
    maf = maf_bin.low + (maf_bin.high - maf_bin.low) * rng.random()
    prior = _hardy_weinberg(maf)
    genotypes = []
    probabilities = []
    for _ in range(N_SAMPLES):
        g = _draw_genotype(rng, prior)
        y = g + maf_bin.sigma * _standard_normal(rng)
        genotypes.append(g)
        probabilities.append(quantize(posterior(y, maf_bin.sigma, prior)))
    causal_for = _causal_for(index_in_bin)
    beta = math.sqrt(q / (2.0 * maf * (1.0 - maf))) if causal_for else 0.0
    return Variant(
        position=position,
        maf=maf,
        maf_bin=maf_bin,
        causal_for=causal_for,
        true_beta=beta,
        genotypes=tuple(genotypes),
        probabilities=tuple(probabilities),
    )


def _plant_phenotype(
    rng: random.Random, name: str, variants: tuple[Variant, ...], q: float
) -> tuple[float, ...]:
    causal = [variant for variant in variants if variant.causal_for == name]
    noise_sd = math.sqrt(1.0 - q * len(causal))
    values = []
    for sample in range(N_SAMPLES):
        genetic = sum(
            variant.true_beta * (variant.genotypes[sample] - 2.0 * variant.maf)
            for variant in causal
        )
        values.append(
            round(genetic + noise_sd * _standard_normal(rng), PHENOTYPE_DECIMALS)
        )
    return tuple(values)


def plant() -> ImputedCohort:
    rng = random.Random(SEED)
    q = causal_variance_explained()
    variants = []
    for bin_index, maf_bin in enumerate(MAF_BINS):
        for index_in_bin in range(VARIANTS_PER_BIN):
            position = 1_000 * (1 + bin_index * VARIANTS_PER_BIN + index_in_bin)
            variants.append(_plant_variant(rng, maf_bin, position, index_in_bin, q))
    planted = tuple(variants)
    phenotypes = {name: _plant_phenotype(rng, name, planted, q) for name in PHENOTYPES}
    return ImputedCohort(
        sample_ids=tuple(f"s{index:04d}" for index in range(N_SAMPLES)),
        variants=planted,
        phenotypes=phenotypes,
    )


def bgen_bytes(cohort: ImputedCohort) -> bytes:
    """Layout 2, zlib, embedded sample IDs. Both BGEN IDs carry ``bgen_id``."""
    fixture = BgenFixture(
        samples=list(cohort.sample_ids), layout=2, compression=1, embed_samples=True
    )
    for variant in cohort.variants:
        fixture.variants.append(
            FixtureVariant(
                chrom=CHROM,
                pos=variant.position,
                variant_id=variant.bgen_id,
                rsid=variant.bgen_id,
                alleles=[REF, ALT],
                bits=PROBABILITY_BITS,
                samples=[SampleProbabilities.diploid(p) for p in variant.probabilities],
            )
        )
    return fixture.build()

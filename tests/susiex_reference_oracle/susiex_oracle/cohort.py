"""A synthetic multi-ancestry cohort written as one PLINK 1 fileset.

Fine-mapping across ancestries is only interesting when the ancestries
disagree about LD, so each population is drawn from its own small pool of
founder haplotypes with its own recombination rate: a sample haplotype copies
one founder and switches to another with a per-variant probability, which
gives block-like LD whose extent differs between populations. Allele
frequencies follow a Balding-Nichols draw around a shared ancestral frequency,
and a fraction of variants is private to one population (monomorphic
elsewhere), which is what exercises a variant missing from one ancestry's
summary statistics and the per-ancestry MAF filter.

Deliberately numpy only. msprime is GPLv3 and kept out of the workspace lock,
and an oracle that skips on a default checkout is one nobody runs; the model
here only has to produce LD that differs by ancestry, not a realistic
coalescent.

Every genotype is called, so the empiroar panel LD and PLINK's agree on which
samples enter each correlation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

CHROM = "1"
"""PLINK chromosome code. `convert` normalizes it to `chr1`, which is the
spelling the exported SuSiEx inputs and `--chr` then share."""

COVARIATE = "noise"


@dataclass(frozen=True)
class Population:
    name: str
    n_samples: int
    switch_rate: float
    """Per-variant probability that a haplotype jumps to another founder."""
    n_founders: int = 24


@dataclass(frozen=True)
class Locus:
    """A contiguous block of variants; regions are cut on these boundaries."""

    start: int
    n_variants: int
    spacing: int = 1_000
    causal: tuple[int, ...] = ()
    """Indices within the locus that carry an effect."""

    @property
    def end(self) -> int:
        return self.start + (self.n_variants - 1) * self.spacing

    @property
    def region(self) -> str:
        return f"chr{CHROM}:{self.start}-{self.end}"


@dataclass(frozen=True)
class CohortSpec:
    populations: tuple[Population, ...]
    loci: tuple[Locus, ...]
    seed: int
    private_fraction: float = 0.05
    fst: float = 0.1
    effect_sd: float = 0.15
    """Per-population effect standard deviation for each causal variant
    (standardized-genotype scale); effects are correlated 0.8 across
    populations."""
    prevalence: float = 0.3
    """Case fraction of the binary trait's liability threshold."""
    tags_per_causal: int = 0
    """Variants right after each causal one that copy its allele, flipped
    per haplotype with probability `tag_noise`. Founder sites are drawn
    independently, so without tags nothing is in near-perfect LD with a
    causal variant in every ancestry and every credible set is a singleton."""
    tag_noise: float = 0.02
    ancestral_range: tuple[float, float] = (0.05, 0.5)
    """Uniform range of the shared ancestral ALT frequency."""
    freq_floor: float = 0.02
    """Per-population frequencies are clipped to `[floor, 1 - floor]`."""


@dataclass
class Cohort:
    prefix: str
    """PLINK prefix (`.bed/.bim/.fam`)."""
    sample_files: dict[str, str]
    """Sample set name to a one-ID-per-line file."""
    phenotype_file: str
    """Tab-separated `IID`, `quant`, `binary`."""
    covariate_file: str
    """Tab-separated `IID` and one pure-noise covariate, `COVARIATE`."""
    variant_ids: list[str] = field(default_factory=list)
    private_to: dict[str, str] = field(default_factory=dict)
    """Variant ID to the one population it segregates in."""


def _population_frequencies(
    rng: np.random.Generator, ancestral: np.ndarray, fst: float, floor: float
) -> np.ndarray:
    scale = (1.0 - fst) / fst
    freq = rng.beta(ancestral * scale, (1.0 - ancestral) * scale)
    return np.clip(freq, floor, 1.0 - floor)


def _haplotypes(
    rng: np.random.Generator, pop: Population, freq: np.ndarray, n_haps: int
) -> np.ndarray:
    """`[n_haps, p]` 0/1 ALT indicators copied from a founder mosaic."""
    p = freq.shape[0]
    founders = (rng.random((pop.n_founders, p)) < freq).astype(np.int8)
    switches = rng.random((n_haps, p)) < pop.switch_rate
    switches[:, 0] = True
    choice = rng.integers(0, pop.n_founders, size=(n_haps, p))
    # Carry the last switch's founder forward: the column index of the most
    # recent switch, per haplotype, then gather.
    cols = np.where(switches, np.arange(p), 0)
    np.maximum.accumulate(cols, axis=1, out=cols)
    rows = np.arange(n_haps)[:, None]
    source = choice[rows, cols]
    return founders[source, np.arange(p)]


def _write_bed(path: str, dosage: np.ndarray) -> None:
    """Variant-major PLINK 1 `.bed`; `dosage[n, p]` counts A1 (= ALT) alleles."""
    n, p = dosage.shape
    # Two bits per sample: 00 = two A1, 10 = het, 11 = zero A1.
    code = np.array([0b11, 0b10, 0b00], dtype=np.uint8)[dosage.T]
    pad = (-n) % 4
    if pad:
        code = np.concatenate([code, np.zeros((p, pad), dtype=np.uint8)], axis=1)
    code = code.reshape(p, -1, 4)
    packed = (
        code[:, :, 0]
        | (code[:, :, 1] << 2)
        | (code[:, :, 2] << 4)
        | (code[:, :, 3] << 6)
    ).astype(np.uint8)
    with open(path, "wb") as fh:
        fh.write(bytes([0x6C, 0x1B, 0x01]))
        fh.write(packed.tobytes())


def write_cohort(spec: CohortSpec, out_dir: str) -> Cohort:
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(spec.seed)
    positions = np.concatenate(
        [
            locus.start + locus.spacing * np.arange(locus.n_variants)
            for locus in spec.loci
        ]
    )
    p = positions.shape[0]
    ancestral = rng.uniform(*spec.ancestral_range, size=p)

    k = len(spec.populations)
    private = rng.random(p) < spec.private_fraction
    owner = rng.integers(0, k, size=p)
    causal = np.concatenate(
        [np.isin(np.arange(locus.n_variants), locus.causal) for locus in spec.loci]
    )
    tag_of = {
        c + t: c
        for c in np.flatnonzero(causal)
        for t in range(1, spec.tags_per_causal + 1)
        if c + t < p and not causal[c + t]
    }
    private &= ~causal
    private[list(tag_of)] = False

    dosages, ids, names = [], [], []
    private_to: dict[str, str] = {}
    variant_ids = [f"{CHROM}:{pos}:A:G" for pos in positions]
    for j in np.flatnonzero(private):
        private_to[variant_ids[j]] = spec.populations[owner[j]].name
    for i, pop in enumerate(spec.populations):
        freq = _population_frequencies(rng, ancestral, spec.fst, spec.freq_floor)
        freq[private & (owner != i)] = 0.0
        haps = _haplotypes(rng, pop, freq, 2 * pop.n_samples)
        for tag, source in tag_of.items():
            flip = rng.random(haps.shape[0]) < spec.tag_noise
            haps[:, tag] = haps[:, source] ^ flip
        dosages.append(haps[0::2] + haps[1::2])
        ids.extend(f"{pop.name}_{s:05d}" for s in range(pop.n_samples))
        names.extend([pop.name] * pop.n_samples)
    dosage = np.concatenate(dosages, axis=0).astype(np.int8)

    # Causal effects, correlated across populations, applied to standardized
    # genotypes within each population so the per-variant variance explained
    # does not depend on that population's allele frequency.
    causal_idx = np.flatnonzero(causal)
    cov = spec.effect_sd**2 * (0.8 + 0.2 * np.eye(k))
    effects = rng.multivariate_normal(np.zeros(k), cov, size=causal_idx.size)
    names_arr = np.array(names)
    liability = np.zeros(dosage.shape[0])
    for i, pop in enumerate(spec.populations):
        rows = names_arr == pop.name
        g = dosage[np.ix_(rows, causal_idx)].astype(float)
        sd = g.std(axis=0)
        sd[sd == 0] = 1.0
        g = (g - g.mean(axis=0)) / sd
        liability[rows] = g @ effects[:, i]
    liability += rng.standard_normal(dosage.shape[0])
    threshold = np.quantile(liability, 1.0 - spec.prevalence)
    binary = (liability > threshold).astype(int)

    prefix = os.path.join(out_dir, "cohort")
    _write_bed(prefix + ".bed", dosage)
    with open(prefix + ".bim", "w") as fh:
        for vid, pos in zip(variant_ids, positions):
            fh.write(f"{CHROM}\t{vid}\t0\t{pos}\tG\tA\n")
    with open(prefix + ".fam", "w") as fh:
        for iid in ids:
            fh.write(f"{iid}\t{iid}\t0\t0\t0\t-9\n")

    sample_files = {}
    for pop in spec.populations:
        path = os.path.join(out_dir, f"{pop.name}.samples.txt")
        with open(path, "w") as fh:
            fh.writelines(f"{iid}\n" for iid, n in zip(ids, names) if n == pop.name)
        sample_files[pop.name] = path

    phenotype_file = os.path.join(out_dir, "phenotypes.tsv")
    with open(phenotype_file, "w") as fh:
        fh.write("IID\tquant\tbinary\n")
        for iid, y, b in zip(ids, liability, binary):
            fh.write(f"{iid}\t{float(y)!r}\t{b}\n")

    covariate_file = os.path.join(out_dir, "covariates.tsv")
    noise = rng.standard_normal(len(ids))
    with open(covariate_file, "w") as fh:
        fh.write(f"IID\t{COVARIATE}\n")
        for iid, c in zip(ids, noise):
            fh.write(f"{iid}\t{float(c)!r}\n")

    return Cohort(
        prefix=prefix,
        sample_files=sample_files,
        phenotype_file=phenotype_file,
        covariate_file=covariate_file,
        variant_ids=variant_ids,
        private_to=private_to,
    )

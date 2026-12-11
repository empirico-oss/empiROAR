"""Planted hard-call cohort for the Firth effect fixture.

One cohort. Dosages are ALT allele counts, 0/1/2, with no missing calls.
The dosage-content hash is SHA-256 of those calls. The hash input is the
variant id, REF, ALT, and the dosage vector. It does not name a tool.

This module does not shell out and does not import the other field-oracle
planters. The refresh script and the Rust test both rebuild from ``plant``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

N_SAMPLES = 2000
CASE_FRACTION = 0.04
N_CASES = 80
N_CONTROLS = N_SAMPLES - N_CASES
MIN_CELL = 25
CHROM = "1"
COVARIATE_NAME = "cov"
SEED = 841
# MAC must clear min_cell 25 at 4% cases. 625 ALT copies is a 0.156 frequency
# and, with the carrier block below, leaves 25 ALT copies in cases.
MAC_CLEARING = 625
# MAF 0.01 on N=2000 is 40 ALT copies. The block keeps 4 of them in cases,
# which is below min_cell. The row is in the matrix anyway.
MAC_MAF_001 = 40
# One common variant. 800 ALT copies is frequency 0.20.
MAC_COMMON = 800
# ALT copies in cases for the large reference-swapped site. The null
# expectation at MAC_CLEARING is MIN_CELL (25). 95 copies realizes log-OR
# about 2.2 on ALT and keeps every cell above the production Fisher gate.
SWAPPED_ALT_CASE_COPIES = 95

EFFECTS: tuple[tuple[str, float], ...] = (
    ("null", 0.0),
    ("log_or_1_0", 1.0),
    ("log_or_1_6", 1.6),
    ("log_or_2_2", 2.2),
    ("log_or_m1_2", -1.2),
)


@dataclass(frozen=True)
class Site:
    variant_id: str
    position: int
    ref: str
    alt: str
    # Allele the planted log-OR is on. The refresh script reports the
    # external tested allele; the Rust test flips beta when that is not ALT.
    effect_allele: str
    dosages: tuple[int, ...]
    true_log_or: float
    reference_swapped: bool

    @property
    def mac(self) -> int:
        return sum(self.dosages)

    @property
    def maf(self) -> float:
        return self.mac / (2 * N_SAMPLES)


@dataclass(frozen=True)
class Cohort:
    sample_ids: tuple[str, ...]
    binary: tuple[int, ...]
    covariate: tuple[float, ...]
    covariate_name: str
    sites: tuple[Site, ...]
    dosage_sha256: str
    seed: int


def sample_ids() -> tuple[str, ...]:
    return tuple(f"s{index:04d}" for index in range(N_SAMPLES))


def _phenotype(rng) -> tuple[int, ...]:
    """80 cases, 1920 controls. No missing phenotypes."""
    order = list(range(N_SAMPLES))
    rng.shuffle(order)
    cases = set(order[:N_CASES])
    return tuple(1 if index in cases else 0 for index in range(N_SAMPLES))


def _covariate(rng) -> tuple[float, ...]:
    raw = rng.normal(0.0, 1.0, size=N_SAMPLES)
    centered = raw - raw.mean()
    scale = float(centered.std())
    if scale == 0.0:
        raise RuntimeError("planted covariate has zero variance")
    return tuple(float(value / scale) for value in centered)


def _place_copies(samples: list[int], n_copies: int, rng) -> dict[int, int]:
    """Place ``n_copies`` ALT alleles as 0/1/2 hard calls on ``samples``.

    No sample receives more than 2. ``n_copies`` must fit in ``2 * len(samples)``.
    """
    capacity = 2 * len(samples)
    if n_copies < 0 or n_copies > capacity:
        raise ValueError(f"cannot place {n_copies} copies on {len(samples)} samples")
    dosages = {sample: 0 for sample in samples}
    doubled = n_copies - len(samples)
    if doubled > 0:
        for sample in rng.choice(samples, size=doubled, replace=False):
            dosages[int(sample)] = 2
        n_copies -= 2 * doubled
    remaining = [sample for sample in samples if dosages[sample] == 0]
    if n_copies:
        for sample in rng.choice(remaining, size=n_copies, replace=False):
            dosages[int(sample)] = 1
    return dosages


def _dosages(
    phenotype: tuple[int, ...],
    *,
    mac: int,
    case_copies: int,
    rng,
) -> tuple[int, ...]:
    cases = [index for index, value in enumerate(phenotype) if value == 1]
    controls = [index for index, value in enumerate(phenotype) if value == 0]
    placed = _place_copies(cases, case_copies, rng)
    placed.update(_place_copies(controls, mac - case_copies, rng))
    return tuple(placed[index] for index in range(N_SAMPLES))


def _copy_log_or(case_alt: int, mac: int) -> float:
    """Allele-count log odds ratio. Deterministic for a fixed case-copy count."""
    import math

    case_alleles = 2 * N_CASES
    control_alleles = 2 * N_CONTROLS
    case_ref = case_alleles - case_alt
    control_alt = mac - case_alt
    control_ref = control_alleles - control_alt
    if min(case_alt, case_ref, control_alt, control_ref) <= 0:
        raise ValueError("log-OR is undefined when a cell is empty")
    return math.log((case_alt / case_ref) / (control_alt / control_ref))


def _min_cell(dosages: tuple[int, ...], phenotype: tuple[int, ...]) -> int:
    cells = {"case_alt": 0, "case_ref": 0, "control_alt": 0, "control_ref": 0}
    for dosage, label in zip(dosages, phenotype):
        arm = "case" if label == 1 else "control"
        cells[f"{arm}_alt"] += dosage
        cells[f"{arm}_ref"] += 2 - dosage
    return min(cells.values())


def _site(
    *,
    position: int,
    ref: str,
    alt: str,
    dosages: tuple[int, ...],
    true_log_or: float,
    effect_allele: str,
    reference_swapped: bool,
) -> Site:
    variant_id = f"chr{CHROM}:{position}:{ref}:{alt}"
    return Site(
        variant_id=variant_id,
        position=position,
        ref=ref,
        alt=alt,
        effect_allele=effect_allele,
        dosages=dosages,
        true_log_or=true_log_or,
        reference_swapped=reference_swapped,
    )


def dosage_sha256(sites: tuple[Site, ...]) -> str:
    """SHA-256 of the planted hard calls.

    Each line is ``variant_id ref alt`` followed by the dosage vector, joined
    by spaces. The input does not name a tool.
    """
    digest = hashlib.sha256()
    for site in sites:
        dosage = " ".join(str(value) for value in site.dosages)
        line = f"{site.variant_id} {site.ref} {site.alt} {dosage}\n"
        digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def plant(seed: int = SEED) -> Cohort:
    """Deterministic v1 cohort. ``seed`` is the only random input."""
    import numpy as np

    rng = np.random.default_rng(seed)
    phenotype = _phenotype(rng)
    covariate = _covariate(rng)
    cases = [index for index, value in enumerate(phenotype) if value == 1]
    sites: list[Site] = []
    position = 1000
    for name, log_or in EFFECTS:
        dosages = _dosages(phenotype, mac=MAC_CLEARING, case_copies=MIN_CELL, rng=rng)
        cell = _min_cell(dosages, phenotype)
        if cell < MIN_CELL:
            raise RuntimeError(f"{name} min cell {cell} is below {MIN_CELL}")
        sites.append(
            _site(
                position=position,
                ref="A",
                alt="C",
                dosages=dosages,
                true_log_or=log_or,
                effect_allele="C",
                reference_swapped=False,
            )
        )
        position += 1

    maf_dosages = _dosages(phenotype, mac=MAC_MAF_001, case_copies=4, rng=rng)
    if abs(sum(maf_dosages) / (2 * N_SAMPLES) - 0.01) > 1e-12:
        raise RuntimeError("MAF 0.01 site does not have frequency 0.01")
    sites.append(
        _site(
            position=position,
            ref="G",
            alt="T",
            dosages=maf_dosages,
            true_log_or=1.0,
            effect_allele="T",
            reference_swapped=False,
        )
    )
    position += 1

    common = _dosages(phenotype, mac=MAC_COMMON, case_copies=40, rng=rng)
    sites.append(
        _site(
            position=position,
            ref="C",
            alt="G",
            dosages=common,
            true_log_or=0.4,
            effect_allele="G",
            reference_swapped=False,
        )
    )
    position += 1

    # Reference-swapped: the stored REF is the allele in the FASTA, and the
    # BIM counted allele is that REF. Dosages stay ALT counts. The effect is
    # planted on REF, so a tool that tests the counted allele reports the
    # opposite sign from an ALT-oriented beta. The planted log-OR is 1.0 on
    # the counted allele, which is a near-null residual once phenotypes are
    # drawn independently of dosage.
    swapped = _dosages(phenotype, mac=MAC_CLEARING, case_copies=MIN_CELL, rng=rng)
    sites.append(
        _site(
            position=position,
            ref="T",
            alt="A",
            dosages=swapped,
            true_log_or=1.0,
            effect_allele="T",
            reference_swapped=True,
        )
    )
    position += 1

    # Same storage swap. Case copies are enriched so the allele table realizes
    # log-OR about 2.2 on ALT. A second complement flips that beta; the
    # relative gap is 2, outside the 1e-2 external tolerance. The near-null
    # swapped site above does not separate a flip from a null residual.
    realized = _copy_log_or(SWAPPED_ALT_CASE_COPIES, MAC_CLEARING)
    if realized < 1.5:
        raise RuntimeError(
            f"swapped ALT-effect log-OR {realized} is too small to catch a sign flip"
        )
    swapped_alt = _dosages(
        phenotype,
        mac=MAC_CLEARING,
        case_copies=SWAPPED_ALT_CASE_COPIES,
        rng=rng,
    )
    cell = _min_cell(swapped_alt, phenotype)
    if cell < MIN_CELL:
        raise RuntimeError(f"swapped ALT-effect min cell {cell} is below {MIN_CELL}")
    sites.append(
        _site(
            position=position,
            ref="G",
            alt="C",
            dosages=swapped_alt,
            true_log_or=2.2,
            effect_allele="C",
            reference_swapped=True,
        )
    )

    planted = tuple(sites)
    if len(cases) != N_CASES:
        raise RuntimeError(f"expected {N_CASES} cases, planted {len(cases)}")
    return Cohort(
        sample_ids=sample_ids(),
        binary=phenotype,
        covariate=covariate,
        covariate_name=COVARIATE_NAME,
        sites=planted,
        dosage_sha256=dosage_sha256(planted),
        seed=seed,
    )


def write_replay(directory: Path, cohort: Cohort | None = None) -> Cohort:
    """Write the dosage JSON the Rust test replays. No tool name in the file."""
    import json

    cohort = plant() if cohort is None else cohort
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "sample_ids": list(cohort.sample_ids),
        "binary": list(cohort.binary),
        "covariate": list(cohort.covariate),
        "covariate_name": cohort.covariate_name,
        "dosage_sha256": cohort.dosage_sha256,
        "seed": cohort.seed,
        "sites": [
            {
                "variant_id": site.variant_id,
                "ref": site.ref,
                "alt": site.alt,
                "dosages": list(site.dosages),
                "reference_swapped": site.reference_swapped,
            }
            for site in cohort.sites
        ],
    }
    (directory / "planted_firth_cohort.json").write_text(json.dumps(payload) + "\n")
    return cohort


def reference_sequence(cohort: Cohort) -> str:
    """FASTA whose base at each site is that site's REF."""
    length = max(site.position for site in cohort.sites)
    sequence = ["N"] * length
    for site in cohort.sites:
        slot = sequence[site.position - 1]
        if slot not in {"N", site.ref}:
            raise RuntimeError(f"{site.variant_id} REF overlaps a different base")
        sequence[site.position - 1] = site.ref
    return "".join(sequence)

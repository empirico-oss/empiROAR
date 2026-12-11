"""Planted rare-variant Firth cohort.

Issue 1085. The existing Firth field cohort plants common ALT-minor sites,
so the sparse carrier path never sees a stored allele that is major. This
cohort is the missing cell: N=800, 80 cases, two covariates, seed 1085,
hard calls. Sites sit on both sides of the default sparse MAC gate (50):

- ALT-minor MAC 40 (sparse) and MAC 60 (dense)
- ALT-major MAC 40 and MAC 8 (sparse; stored dosage is the common allele)
- MAF 0.25 control (dense)

Dosages in the JSON are stored ALT counts, 0/1/2. ``alt_major`` records
that the rare allele is REF. The dosage-content hash is SHA-256 of the
variant id, REF, ALT, and the stored dosage vector. It does not name a tool.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

N_SAMPLES = 800
N_CASES = 80
CHROM = "1"
SEED = 1085
SPARSE_MAC_THRESHOLD = 50

# (name, rare-allele copies, rare copies in cases, stored ALT is major)
SITES: tuple[tuple[str, int, int, bool], ...] = (
    ("alt_minor_mac40", 40, 12, False),
    ("alt_minor_mac60", 60, 16, False),
    ("alt_major_mac40", 40, 12, True),
    ("alt_major_mac8", 8, 3, True),
    ("common_maf025", 400, 50, False),
)


@dataclass(frozen=True)
class Site:
    variant_id: str
    position: int
    ref: str
    alt: str
    dosages: tuple[int, ...]
    alt_major: bool
    rare_mac: int

    @property
    def counted_allele(self) -> str:
        """BIM A1. REGENIE tests this allele."""
        return self.ref if self.alt_major else self.alt


@dataclass(frozen=True)
class Cohort:
    sample_ids: tuple[str, ...]
    binary: tuple[int, ...]
    cov1: tuple[float, ...]
    cov2: tuple[float, ...]
    sites: tuple[Site, ...]
    dosage_sha256: str
    seed: int


def sample_ids() -> tuple[str, ...]:
    return tuple(f"s{index:04d}" for index in range(N_SAMPLES))


def _place(samples: list[int], n_copies: int, rng) -> dict[int, int]:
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


def _rare_dosages(
    phenotype: tuple[int, ...], mac: int, case_copies: int, rng
) -> tuple[int, ...]:
    cases = [index for index, value in enumerate(phenotype) if value == 1]
    controls = [index for index, value in enumerate(phenotype) if value == 0]
    placed = _place(cases, case_copies, rng)
    placed.update(_place(controls, mac - case_copies, rng))
    return tuple(placed[index] for index in range(N_SAMPLES))


def dosage_sha256(sites: tuple[Site, ...]) -> str:
    digest = hashlib.sha256()
    for site in sites:
        dosage = " ".join(str(value) for value in site.dosages)
        line = f"{site.variant_id} {site.ref} {site.alt} {dosage}\n"
        digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def plant(seed: int = SEED) -> Cohort:
    """Deterministic rare-variant cohort. ``seed`` is the only random input."""
    import numpy as np

    rng = np.random.default_rng(seed)
    order = rng.permutation(N_SAMPLES)
    phenotype_arr = np.zeros(N_SAMPLES, dtype=int)
    phenotype_arr[order[:N_CASES]] = 1
    phenotype = tuple(int(value) for value in phenotype_arr)
    cov1 = tuple(float(value) for value in rng.normal(size=N_SAMPLES))
    cov2 = tuple(
        float(value) for value in rng.normal(size=N_SAMPLES) + 0.8 * phenotype_arr
    )

    sites: list[Site] = []
    position = 1000
    for _name, rare_mac, case_copies, alt_major in SITES:
        rare = _rare_dosages(phenotype, rare_mac, case_copies, rng)
        stored = tuple((2 - dosage) if alt_major else dosage for dosage in rare)
        if alt_major and sum(stored) <= N_SAMPLES:
            raise RuntimeError(
                f"position {position} was marked alt-major but mean dosage <= 1"
            )
        if not alt_major and sum(stored) >= N_SAMPLES:
            raise RuntimeError(
                f"position {position} was marked alt-minor but mean dosage >= 1"
            )
        if sum(2 - dosage for dosage in stored) != rare_mac and alt_major:
            raise RuntimeError("alt-major stored dosages do not recover the rare MAC")
        if not alt_major and sum(stored) != rare_mac:
            raise RuntimeError("alt-minor stored dosages do not recover the rare MAC")
        sites.append(
            Site(
                variant_id=f"chr{CHROM}:{position}:A:G",
                position=position,
                ref="A",
                alt="G",
                dosages=stored,
                alt_major=alt_major,
                rare_mac=rare_mac,
            )
        )
        position += 1

    planted = tuple(sites)
    if sum(phenotype) != N_CASES:
        raise RuntimeError(f"expected {N_CASES} cases")
    return Cohort(
        sample_ids=sample_ids(),
        binary=phenotype,
        cov1=cov1,
        cov2=cov2,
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
        "cov1": list(cohort.cov1),
        "cov2": list(cohort.cov2),
        "dosage_sha256": cohort.dosage_sha256,
        "seed": cohort.seed,
        "n_samples": N_SAMPLES,
        "sparse_mac_threshold": SPARSE_MAC_THRESHOLD,
        "sites": [
            {
                "variant_id": site.variant_id,
                "ref": site.ref,
                "alt": site.alt,
                "dosages": list(site.dosages),
                "alt_major": site.alt_major,
                "rare_mac": site.rare_mac,
            }
            for site in cohort.sites
        ],
    }
    (directory / "planted_firth_rare_cohort.json").write_text(
        json.dumps(payload) + "\n"
    )
    return cohort


def reference_sequence(cohort: Cohort) -> str:
    length = max(site.position for site in cohort.sites)
    sequence = ["N"] * length
    for site in cohort.sites:
        sequence[site.position - 1] = site.ref
    return "".join(sequence)

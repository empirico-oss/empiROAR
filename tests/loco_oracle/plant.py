"""Plant a covariate and two phenotypes on a dosage matrix.

No GWAS import, no WGR import, no ``execute_gwas_analysis``. The simulation
crate does not plant phenotypes; this module is the only place that does.

Quantitative model, called dosages only::

    y = intercept + beta * g_alt + covariate_effect * covariate + noise

A missing genotype contributes nothing to the linear predictor and is not
imputed. ``planted_beta`` is the slope that was added. It is not an expected
MLE once noise is non-zero, and it is not an expected LOCO offset.

Binary model, same dosages and the same covariate::

    logit(p) = intercept_log_odds + log_or * g_alt + covariate_effect * covariate

``planted_log_or`` is the coefficient of that draw. It is not the expected
logistic MLE. The realised case count is recorded because prevalence is aimed
away from 0.5 and a later stream must not assume 50%.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

from constants import (
    BINARY_DRAW_SEED,
    BINARY_NAME,
    BLOCK_SIZE,
    CAUSAL_ROLE,
    COVARIATE_EFFECT,
    COVARIATE_NAME,
    COVARIATE_SEED,
    INTERCEPT,
    PLANTED_BETA,
    PLANTED_LOG_OR,
    QUANTITATIVE_NAME,
    QUANTITATIVE_NOISE_SEED,
    REFERENCE_SWAPPED_ROLE,
    TARGET_CASE_FRACTION,
)


@dataclass(frozen=True)
class GenotypeMatrix:
    """ALT dosages the planter consumes. ``None`` is a missing call.

    ``reference_swapped`` is a label. When the simulation reference pass
    produced a swapped row, the source sets it. When it did not, the label
    stays false and the projector records that rather than rewriting a dosage.
    """

    sample_ids: tuple[str, ...]
    chroms: tuple[str, ...]
    positions: tuple[int, ...]
    refs: tuple[str, ...]
    alts: tuple[str, ...]
    dosages: tuple[tuple[int | None, ...], ...]
    roles: tuple[str, ...]
    reference_swapped: tuple[bool, ...]
    causal_index: int

    def __post_init__(self) -> None:
        n_sites = len(self.positions)
        if n_sites == 0:
            raise ValueError("genotype matrix has no sites")
        if not (
            n_sites
            == len(self.chroms)
            == len(self.refs)
            == len(self.alts)
            == len(self.dosages)
            == len(self.roles)
            == len(self.reference_swapped)
        ):
            raise ValueError("genotype matrix columns disagree on site count")
        if self.causal_index < 0 or self.causal_index >= n_sites:
            raise ValueError(f"causal_index {self.causal_index} outside 0..{n_sites}")
        n_samples = len(self.sample_ids)
        if n_samples == 0:
            raise ValueError("genotype matrix has no samples")
        if len(set(self.sample_ids)) != n_samples:
            raise ValueError("sample ids are not unique")
        for site, row in enumerate(self.dosages):
            if len(row) != n_samples:
                raise ValueError(
                    f"site {site} has {len(row)} dosages, cohort has {n_samples}"
                )
            for dosage in row:
                if dosage is not None and dosage not in (0, 1, 2):
                    raise ValueError(
                        f"site {site} dosage {dosage} is not 0, 1, 2, or missing"
                    )

    @property
    def n_samples(self) -> int:
        return len(self.sample_ids)

    @property
    def n_sites(self) -> int:
        return len(self.positions)

    def variant_id(self, index: int) -> str:
        return (
            f"{self.chroms[index]}:{self.positions[index]}:"
            f"{self.refs[index]}:{self.alts[index]}"
        )

    def causal_dosages(self) -> tuple[int | None, ...]:
        return self.dosages[self.causal_index]


@dataclass(frozen=True)
class PlantedCohort:
    """A genotype matrix plus the phenotypes planted on it.

    ``block_size`` is the constant later tools are told. It is not inferred
    from the variant count.
    """

    genotypes: GenotypeMatrix
    covariate_name: str
    covariate: tuple[float, ...]
    quantitative_name: str
    quantitative: tuple[float, ...]
    binary_name: str
    binary: tuple[int, ...]
    intercept: float
    planted_beta: float
    covariate_effect: float
    planted_log_or: float
    binary_intercept_log_odds: float
    noise: tuple[float, ...]
    block_size: int
    case_count: int
    quantitative_noise_seed: int
    binary_draw_seed: int

    def __post_init__(self) -> None:
        n = self.genotypes.n_samples
        for name, values in (
            ("covariate", self.covariate),
            ("quantitative", self.quantitative),
            ("binary", self.binary),
            ("noise", self.noise),
        ):
            if len(values) != n:
                raise ValueError(f"{name} has length {len(values)}, cohort has {n}")
        if self.case_count != sum(self.binary):
            raise ValueError("case_count does not match the binary phenotype")
        if self.block_size != BLOCK_SIZE:
            raise ValueError(f"block_size must be the shared constant {BLOCK_SIZE}")
        if any(value not in (0, 1) for value in self.binary):
            raise ValueError("binary phenotype must be 0/1")

    @property
    def sample_ids(self) -> tuple[str, ...]:
        return self.genotypes.sample_ids

    @property
    def n_samples(self) -> int:
        return self.genotypes.n_samples

    @property
    def n_controls(self) -> int:
        return self.n_samples - self.case_count

    def dosage_sha256(self) -> str:
        """Stable hash of the dosage matrix a later snapshot records.

        Missing is the token ``.``. Order is site-major, sample-minor, which
        is the order ``genotypes.dosages`` already has.
        """
        parts: list[str] = []
        for index, row in enumerate(self.genotypes.dosages):
            cells = ["." if dosage is None else str(dosage) for dosage in row]
            parts.append(f"{self.genotypes.variant_id(index)}\t{','.join(cells)}")
        payload = "\n".join(parts).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def _xorshift64(seed: int):
    state = seed & 0xFFFFFFFFFFFFFFFF or 1

    def draw() -> int:
        nonlocal state
        state ^= (state << 13) & 0xFFFFFFFFFFFFFFFF
        state ^= state >> 7
        state ^= (state << 17) & 0xFFFFFFFFFFFFFFFF
        return state

    return draw


def _unit_uniform(seed: int, n: int) -> tuple[float, ...]:
    """Deterministic uniforms in (0, 1). Not ``random``; the seed is the contract."""
    draw = _xorshift64(seed)
    return tuple((draw() % 1_000_000 + 1) / 1_000_001 for _ in range(n))


def _standard_normal(seed: int, n: int) -> tuple[float, ...]:
    """Box-Muller pairs from :func:`_unit_uniform`. Length ``n``, trailing draw dropped."""
    uniforms = _unit_uniform(seed, n + (n % 2))
    values: list[float] = []
    for index in range(0, len(uniforms), 2):
        u1 = uniforms[index]
        u2 = uniforms[index + 1]
        radius = math.sqrt(-2.0 * math.log(u1))
        values.append(radius * math.cos(2.0 * math.pi * u2))
        values.append(radius * math.sin(2.0 * math.pi * u2))
    return tuple(values[:n])


def covariate_values(n: int, seed: int = COVARIATE_SEED) -> tuple[float, ...]:
    """One non-intercept covariate. Mean is not zero, so it is not a column of ones."""
    draw = _xorshift64(seed)
    values = tuple((draw() % 1000) / 100.0 for _ in range(n))
    if len(set(values)) < 2:
        raise ValueError("covariate is constant")
    return values


def _called(dosage: int | None) -> int:
    return 0 if dosage is None else dosage


def quantitative_phenotype(
    dosages: tuple[int | None, ...],
    covariate: tuple[float, ...],
    *,
    intercept: float = INTERCEPT,
    beta: float = PLANTED_BETA,
    covariate_effect: float = COVARIATE_EFFECT,
    noise_scale: float = 0.0,
    noise_seed: int = QUANTITATIVE_NOISE_SEED,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return ``(y, noise)``. ``noise_scale=0`` is the noiseless draw the test recovers."""
    n = len(dosages)
    if len(covariate) != n:
        raise ValueError("covariate length does not match dosages")
    noise = (
        tuple(0.0 for _ in range(n))
        if noise_scale == 0.0
        else tuple(noise_scale * value for value in _standard_normal(noise_seed, n))
    )
    phenotype = tuple(
        intercept + beta * _called(dosage) + covariate_effect * cov + noise_i
        for dosage, cov, noise_i in zip(dosages, covariate, noise, strict=True)
    )
    return phenotype, noise


def _logit(value: float) -> float:
    if value <= 0.0 or value >= 1.0:
        raise ValueError(f"prevalence {value} is not in (0, 1)")
    return math.log(value / (1.0 - value))


def binary_intercept_for_prevalence(
    dosages: tuple[int | None, ...],
    covariate: tuple[float, ...],
    *,
    log_or: float,
    covariate_effect: float,
    prevalence: float,
) -> float:
    """Intercept on the log-odds scale that centres mean risk at ``prevalence``.

    Solves ``mean(sigmoid(a + log_or * g + covariate_effect * c)) = prevalence``
    by bisection. The draw is still Bernoulli, so the realised case count is
    not exactly ``prevalence * n``.
    """
    n = len(dosages)
    if len(covariate) != n:
        raise ValueError("covariate length does not match dosages")
    linear = tuple(
        log_or * _called(dosage) + covariate_effect * cov
        for dosage, cov in zip(dosages, covariate, strict=True)
    )

    def mean_risk(intercept: float) -> float:
        total = 0.0
        for value in linear:
            total += _sigmoid(intercept + value)
        return total / n

    low = -40.0
    high = 40.0
    if mean_risk(low) > prevalence or mean_risk(high) < prevalence:
        raise ValueError(
            "prevalence is outside the range the linear predictor can reach"
        )
    for _ in range(80):
        mid = 0.5 * (low + high)
        if mean_risk(mid) < prevalence:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def binary_phenotype(
    dosages: tuple[int | None, ...],
    covariate: tuple[float, ...],
    *,
    log_or: float = PLANTED_LOG_OR,
    covariate_effect: float = COVARIATE_EFFECT,
    prevalence: float = TARGET_CASE_FRACTION,
    seed: int = BINARY_DRAW_SEED,
) -> tuple[tuple[int, ...], float]:
    """Bernoulli draw. Returns ``(labels, intercept_log_odds)``.

    The intercept is chosen so the mean risk is ``prevalence``. The planted
    log-OR is the coefficient of the draw, not an expected MLE.
    """
    intercept = binary_intercept_for_prevalence(
        dosages,
        covariate,
        log_or=log_or,
        covariate_effect=covariate_effect,
        prevalence=prevalence,
    )
    uniforms = _unit_uniform(seed, len(dosages))
    labels = tuple(
        1
        if uniform
        < _sigmoid(intercept + log_or * _called(dosage) + covariate_effect * cov)
        else 0
        for uniform, dosage, cov in zip(uniforms, dosages, covariate, strict=True)
    )
    return labels, intercept


def plant(
    genotypes: GenotypeMatrix,
    *,
    noise_scale: float = 0.25,
    noise_seed: int = QUANTITATIVE_NOISE_SEED,
    binary_seed: int = BINARY_DRAW_SEED,
    prevalence: float = TARGET_CASE_FRACTION,
) -> PlantedCohort:
    """Plant the shared covariate and both phenotypes on ``genotypes``.

    Sample count is not restricted to ``N_SAMPLES``. The unit test plants a
    short hand matrix. The checked-in cohort is what ``genotype_source`` builds.
    """
    if CAUSAL_ROLE not in genotypes.roles:
        raise ValueError(f"genotype matrix has no {CAUSAL_ROLE!r} site")
    if genotypes.roles[genotypes.causal_index] != CAUSAL_ROLE:
        raise ValueError("causal_index does not name the causal site")
    covariate = covariate_values(genotypes.n_samples)
    dosages = genotypes.causal_dosages()
    quantitative, noise = quantitative_phenotype(
        dosages,
        covariate,
        noise_scale=noise_scale,
        noise_seed=noise_seed,
    )
    binary, binary_intercept = binary_phenotype(
        dosages,
        covariate,
        prevalence=prevalence,
        seed=binary_seed,
    )
    case_count = sum(binary)
    if case_count == 0 or case_count == genotypes.n_samples:
        raise ValueError(
            f"binary draw produced {case_count} cases of {genotypes.n_samples}"
        )
    return PlantedCohort(
        genotypes=genotypes,
        covariate_name=COVARIATE_NAME,
        covariate=covariate,
        quantitative_name=QUANTITATIVE_NAME,
        quantitative=quantitative,
        binary_name=BINARY_NAME,
        binary=binary,
        intercept=INTERCEPT,
        planted_beta=PLANTED_BETA,
        covariate_effect=COVARIATE_EFFECT,
        planted_log_or=PLANTED_LOG_OR,
        binary_intercept_log_odds=binary_intercept,
        noise=noise,
        block_size=BLOCK_SIZE,
        case_count=case_count,
        quantitative_noise_seed=noise_seed,
        binary_draw_seed=binary_seed,
    )


def hand_matrix(
    *,
    n_samples: int,
    dosages: tuple[int | None, ...],
    chrom: str = "chr1",
    position: int = 100,
) -> GenotypeMatrix:
    """One-site matrix for the planter unit test. Not the checked-in cohort."""
    if len(dosages) != n_samples:
        raise ValueError("hand matrix dosage length does not match n_samples")
    sample_ids = tuple(f"s{index:04d}" for index in range(n_samples))
    return GenotypeMatrix(
        sample_ids=sample_ids,
        chroms=(chrom,),
        positions=(position,),
        refs=("A",),
        alts=("C",),
        dosages=(dosages,),
        roles=(CAUSAL_ROLE,),
        reference_swapped=(False,),
        causal_index=0,
    )


def reference_swapped_site(cohort: PlantedCohort) -> int | None:
    """Index of the labelled swap, or ``None`` when the reference pass produced none."""
    matches = [
        index
        for index, swapped in enumerate(cohort.genotypes.reference_swapped)
        if swapped or cohort.genotypes.roles[index] == REFERENCE_SWAPPED_ROLE
    ]
    if not matches:
        return None
    return matches[0]

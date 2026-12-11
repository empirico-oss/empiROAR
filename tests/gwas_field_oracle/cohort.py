"""Hand-planted 64-sample cohort for the GWAS field oracle.

Dosages are ALT allele counts (0, 1, 2) or ``None`` when the call is missing.
Phenotype masks are the same values the parquet writer and the PLINK phenotype
writer both consume. ``true_beta`` is the planted quantitative slope on called
dosages; it is not an expected statistic.
"""

from __future__ import annotations

from dataclasses import dataclass

N_SAMPLES = 64
# crates/empiroar-gwas/src/vectorized_batch_processor/config.rs
MIN_QT_SAMPLES = 10
CHROM = "1"

# Phenotype-missing samples, and the one sample missing in both genotype and
# phenotype on the sites that plant a shared missing call.
PHENO_MISSING = frozenset({8, 40, 55})
BOTH_MISSING = 20
# Quantitative NA on a called genotype. Not in the binary missing set.
QT_CALLED_NA = 12

ROLES = (
    "ref_major",
    "alt_major",
    "reference_swapped",
    "indel",
    "gt_missing_cases",
    "null",
    "underflow_fisher",
    "cases_all_missing",
    "complete_call",
)


@dataclass(frozen=True)
class Site:
    role: str
    position: int
    ref: str
    alt: str
    # BIM A1/A2 before ``--reference``. A1 is the PLINK counted allele.
    bim_a1: str
    bim_a2: str
    dosages: tuple[int | None, ...]
    true_beta: float

    @property
    def variant_id(self) -> str:
        return f"chr{CHROM}:{self.position}:{self.ref}:{self.alt}"

    @property
    def bim_id(self) -> str:
        return f"{CHROM}:{self.position}:{self.bim_a1}:{self.bim_a2}"


@dataclass(frozen=True)
class Cohort:
    sample_ids: tuple[str, ...]
    binary: tuple[int | None, ...]
    quantitative: tuple[float | None, ...]
    sites: tuple[Site, ...]
    reference: str

    def phenotype_present(self, index: int, *, quantitative: bool) -> bool:
        if quantitative:
            return self.quantitative[index] is not None
        return self.binary[index] is not None


def sample_ids() -> tuple[str, ...]:
    return tuple(f"s{index:02d}" for index in range(N_SAMPLES))


def binary_phenotype() -> tuple[int | None, ...]:
    """32 controls, 29 cases, 3 phenotype-missing. 0 = control, 1 = case."""
    values: list[int | None] = []
    for index in range(N_SAMPLES):
        if index in PHENO_MISSING:
            values.append(None)
        elif index < 32:
            values.append(0)
        else:
            values.append(1)
    return tuple(values)


def quantitative_phenotype(sites: tuple[Site, ...]) -> tuple[float | None, ...]:
    """Planted linear signal plus the two quantitative masks.

    ``QT_CALLED_NA`` is missing on a called genotype. ``BOTH_MISSING`` is
    missing here and in the genotype of every site that plants that sample.
    After both masks the called quantitative n stays above ``MIN_QT_SAMPLES``.
    """
    signal = next(site for site in sites if site.role == "ref_major")
    values: list[float | None] = []
    for index in range(N_SAMPLES):
        if index in PHENO_MISSING or index in {QT_CALLED_NA, BOTH_MISSING}:
            values.append(None)
            continue
        dosage = signal.dosages[index]
        called = 0 if dosage is None else dosage
        values.append(0.4 * called + ((index % 7) - 3) * 0.05)
    return tuple(values)


def _repeat(
    pattern: tuple[int | None, ...], *, both_missing: bool
) -> tuple[int | None, ...]:
    values = [pattern[index % len(pattern)] for index in range(N_SAMPLES)]
    if both_missing:
        values[BOTH_MISSING] = None
    return tuple(values)


def _gt_missing_cases() -> tuple[int | None, ...]:
    """Called controls, missingness concentrated in cases, one shared miss."""
    values: list[int | None] = []
    for index in range(N_SAMPLES):
        if index == BOTH_MISSING:
            values.append(None)
        elif index < 32:
            values.append(index % 3)
        elif index in PHENO_MISSING:
            values.append(0)
        elif (index - 32) % 3 == 0:
            values.append(None)
        else:
            values.append(2 if (index - 32) % 3 == 1 else 1)
    return tuple(values)


def _cases_all_missing() -> tuple[int | None, ...]:
    """Every phenotype-present case call is missing. Controls stay called."""
    values: list[int | None] = []
    for index in range(N_SAMPLES):
        if index < 32 and index != BOTH_MISSING:
            values.append(index % 2)
        else:
            values.append(None)
    return tuple(values)


def _underflow() -> tuple[int | None, ...]:
    """Small-cohort stand-in for the scipy underflow table.

    The 420_000-cell table cannot be a genotype row of 64 samples. This site
    keeps a zero cell so the row is routed to Fisher; the scipy literal lives
    in the expected file, not in these dosages.
    """
    values: list[int | None] = []
    for index in range(N_SAMPLES):
        if index == BOTH_MISSING:
            values.append(None)
        elif index < 32:
            values.append(0)
        elif index in PHENO_MISSING:
            values.append(0)
        else:
            values.append(2)
    return tuple(values)


def sites() -> tuple[Site, ...]:
    ref_major = _repeat((0, 0, 0, 1), both_missing=True)
    alt_major = _repeat((2, 2, 2, 1), both_missing=True)
    swapped = _repeat((0, 1, 0, 2), both_missing=True)
    indel = _repeat((0, 0, 1, 2), both_missing=True)
    null = _repeat((0, 1, 2, 1), both_missing=True)
    # No genotype missingness. The quantitative NA is a called genotype, so
    # PLINK's T_STAT is the complete-call statistic the Rust test squares.
    complete = _repeat((0, 1, 2, 1, 0, 2), both_missing=False)
    planted = (
        Site("ref_major", 1, "A", "C", "C", "A", ref_major, 0.4),
        Site("alt_major", 2, "C", "G", "G", "C", alt_major, -0.25),
        # Position 3 reference base is G. BIM A1 is that base, so --reference
        # marks the row Swapped and stores ALT as T.
        Site("reference_swapped", 3, "G", "T", "G", "T", swapped, 0.15),
        # Span AC occupies positions 5-6, so the next site starts at 7.
        Site("indel", 5, "AC", "A", "A", "AC", indel, 0.1),
        Site("gt_missing_cases", 7, "G", "T", "T", "G", _gt_missing_cases(), 0.3),
        Site("null", 8, "T", "A", "A", "T", null, 0.0),
        Site("underflow_fisher", 9, "A", "G", "G", "A", _underflow(), 0.5),
        Site("cases_all_missing", 10, "C", "A", "A", "C", _cases_all_missing(), 0.0),
        Site("complete_call", 11, "G", "A", "A", "G", complete, 0.2),
    )
    by_role = {site.role: site for site in planted}
    return tuple(by_role[role] for role in ROLES)


def reference_sequence(planted: tuple[Site, ...]) -> str:
    """FASTA whose span at each site equals that site's REF, including the indel."""
    length = max(site.position + len(site.ref) - 1 for site in planted)
    sequence = ["N"] * length
    for site in planted:
        start = site.position - 1
        for offset, base in enumerate(site.ref):
            current = sequence[start + offset]
            if current not in {"N", base}:
                raise ValueError(
                    f"{site.role} REF overlaps a different base at {start + offset + 1}"
                )
            sequence[start + offset] = base
    return "".join(sequence)


def plant() -> Cohort:
    planted_sites = sites()
    cohort = Cohort(
        sample_ids=sample_ids(),
        binary=binary_phenotype(),
        quantitative=quantitative_phenotype(planted_sites),
        sites=planted_sites,
        reference=reference_sequence(planted_sites),
    )
    _check(cohort)
    return cohort


def _check(cohort: Cohort) -> None:
    if len(cohort.sample_ids) != N_SAMPLES:
        raise ValueError(f"expected {N_SAMPLES} samples")
    roles = [site.role for site in cohort.sites]
    if roles != list(ROLES):
        raise ValueError(f"site roles drifted: {roles}")
    positions = [site.position for site in cohort.sites]
    if len(set(positions)) != len(positions):
        raise ValueError("site positions must be unique")
    for site in cohort.sites:
        if len(site.dosages) != N_SAMPLES:
            raise ValueError(f"{site.role} dosage length")
        if site.position < 1 or site.position > len(cohort.reference):
            raise ValueError(f"{site.role} position outside the reference")
        span = cohort.reference[site.position - 1 : site.position - 1 + len(site.ref)]
        if span != site.ref:
            raise ValueError(f"{site.role} REF {site.ref} != reference span {span}")
    qt_present = sum(value is not None for value in cohort.quantitative)
    if qt_present <= MIN_QT_SAMPLES:
        raise ValueError(f"quantitative n {qt_present} is not above {MIN_QT_SAMPLES}")
    both = cohort.sites[0].dosages[BOTH_MISSING]
    if both is not None or cohort.quantitative[BOTH_MISSING] is not None:
        raise ValueError(
            "shared sample must be missing in genotype and quantitative phenotype"
        )
    if cohort.binary[BOTH_MISSING] is None:
        raise ValueError("shared genotype-missing sample stays a binary case")
    called_na = next(site for site in cohort.sites if site.role == "ref_major")
    if (
        called_na.dosages[QT_CALLED_NA] is None
        or cohort.quantitative[QT_CALLED_NA] is not None
    ):
        raise ValueError("quantitative NA must land on a called genotype")
    cases_missing = next(
        site for site in cohort.sites if site.role == "cases_all_missing"
    )
    for index, phenotype in enumerate(cohort.binary):
        if phenotype == 1 and cases_missing.dosages[index] is not None:
            raise ValueError("cases_all_missing still has a called case")

"""Plant genotype and phenotype missingness on a copy of a dosage matrix.

The existing LOCO cohort keeps one masked site and fully observed phenotypes.
This module does not edit that matrix. It returns a new ``GenotypeMatrix``
and phenotype masks a later snapshot records.

Genotype missingness is drawn on the called dosages. A missing call is
``None``. The roles name the sites the oracle must keep:

- ``spread``: about 30% of background sites, each missing 0.5% to 10% of samples
- ``heavy``: a few background sites missing 20% to 30%
- ``rare``: a low-MAC site (5 to 20 alternate alleles) with missing calls
- ``differential_cases`` / ``differential_controls``: missing calls concentrated
  in binary cases, or in controls
- ``called_monomorphic``: every remaining called sample is reference
- ``cases_all_missing``: every case call is missing; controls stay called
- ``half_cohort``: missing calls only in the second half of the sample list
- ``causal``: the planted causal site, with missing calls, so the planted
  effect is estimated through missing data

Phenotype missingness is a per-trait mask. Quantitative traits store ``NaN``.
Binary traits store ``None`` and are written as ``NA``. One binary trait's
mask is the union of its own draw and the causal site's genotype misses, so
the two missingness patterns are correlated. Masks are applied after the
phenotypes are planted, so the plant itself still sees called dosages.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from plant import GenotypeMatrix, _xorshift64

MISSINGNESS_SEED = 0x4D_4953_535F_4F52_4143
TRAIT_NAMES = ("qt1", "qt2", "bt1", "bt2")
QUANTITATIVE_TRAITS = ("qt1", "qt2")
BINARY_TRAITS = ("bt1", "bt2")
# Rates the refresh records. The draw is deterministic in MISSINGNESS_SEED.
SPREAD_SITE_FRACTION = 0.30
SPREAD_RATE_MIN = 0.005
SPREAD_RATE_MAX = 0.10
HEAVY_SITE_COUNT = 2
HEAVY_RATE_MIN = 0.20
HEAVY_RATE_MAX = 0.30
RARE_MAC_MIN = 5
# The checked-in tree's lowest non-trivial MAC is above 20, so the window
# reaches the rarest background site the cohort actually has. A site in the
# bottom quarter of the MAC distribution is still where mean imputation moves
# the dosage most.
RARE_MAC_MAX = 80
DIFFERENTIAL_CASE_RATE = 0.40
DIFFERENTIAL_CONTROL_RATE = 0.01
HALF_COHORT_RATE = 0.25
CAUSAL_MISSING_RATE = 0.08
# REGENIE's default above 5,000 analyzed samples is 5-fold CV. At or below
# that count a binary step 1 forces leave-one-out and ignores --cv. The WGR
# comparison is that default, so every trait it reads stays above the line,
# and every site keeps more than 5,000 called genotypes. The floor is
# exclusive of equality: a count that lands on exactly 5,000 is one sample
# away from the switch. qt2 is the wide mask that makes a width-2 GWAS slice
# a different sample set; it is not a WGR comparison.
BINARY_CALLED_FLOOR = 5000
CALLED_GENOTYPE_FLOOR = 5000
MISSINGNESS_N_SAMPLES = 25_000
WGR_COMPARED_TRAITS = ("qt1", "bt1")
PHENOTYPE_RATES = {"qt1": 0.02, "qt2": 0.12, "bt1": 0.02, "bt2": 0.03}


class MissingnessPlantError(ValueError):
    """The matrix cannot host the named missingness pattern."""


@dataclass(frozen=True)
class PhenotypeMasks:
    """Per-trait sample indices whose phenotype is missing.

    ``correlated_trait`` is the binary trait whose mask includes the causal
    site's genotype misses. ``correlated_with`` is that site's variant id.
    """

    missing: dict[str, frozenset[int]]
    rates: dict[str, float]
    correlated_trait: str
    correlated_with: str

    def is_missing(self, trait: str, sample: int) -> bool:
        return sample in self.missing[trait]


def _draw(seed: int):
    return _xorshift64(seed)


def _unit(draw) -> float:
    return (draw() % 1_000_000 + 1) / 1_000_001


def _pick(draw, candidates: list[int], forbidden: set[int]) -> int:
    pool = [index for index in candidates if index not in forbidden]
    if not pool:
        raise MissingnessPlantError("no site left for the next missingness role")
    return pool[draw() % len(pool)]


def _mask_samples(
    draw, n_samples: int, rate: float, eligible: set[int] | None = None
) -> set[int]:
    """Bernoulli mask. ``eligible`` restricts the draw; other samples stay called."""
    chosen: set[int] = set()
    universe = eligible if eligible is not None else set(range(n_samples))
    for sample in sorted(universe):
        if _unit(draw) < rate:
            chosen.add(sample)
    return chosen


def _apply(dosages: list[int | None], missing: set[int]) -> None:
    for sample in missing:
        dosages[sample] = None


def _cap_called(n_samples: int, missing: set[int]) -> set[int]:
    """Keep more than ``CALLED_GENOTYPE_FLOOR`` called samples.

    A cohort already at or under the floor is left as drawn. The hand matrix
    is that cohort. On the 25,000-sample snapshot the cap is what stops a
    heavy or differential mask from dropping called genotypes to the line
    where REGENIE's binary default stops being 5-fold.
    """
    if n_samples <= CALLED_GENOTYPE_FLOOR:
        return missing
    allowed = n_samples - CALLED_GENOTYPE_FLOOR - 1
    if len(missing) <= allowed:
        return missing
    return set(sorted(missing)[:allowed])


def _called_alt(dosages: list[int | None]) -> int:
    return sum(dosage for dosage in dosages if dosage is not None)


def _called_variance(dosages: list[int | None]) -> float:
    called = [dosage for dosage in dosages if dosage is not None]
    if len(called) < 2:
        return 0.0
    mean = sum(called) / len(called)
    return sum((dosage - mean) ** 2 for dosage in called) / len(called)


def _mac(dosages: list[int | None]) -> int:
    called = [dosage for dosage in dosages if dosage is not None]
    alt = sum(called)
    return min(alt, 2 * len(called) - alt)


def plant_genotype_missingness(
    matrix: GenotypeMatrix,
    *,
    case_labels: tuple[int, ...],
    seed: int = MISSINGNESS_SEED,
) -> tuple[GenotypeMatrix, dict[str, object]]:
    """Return a new matrix and the manifest of the masks that were planted.

    ``case_labels`` is the binary phenotype the differential and
    cases-all-missing roles use. It is the unmasked plant, so those roles
    name the same people the phenotype file will call cases before phenotype
    masks are applied.
    """
    n_samples = matrix.n_samples
    if len(case_labels) != n_samples:
        raise MissingnessPlantError("case labels do not match the sample count")
    cases = {index for index, label in enumerate(case_labels) if label == 1}
    controls = set(range(n_samples)) - cases
    if len(cases) < 20 or len(controls) < 20:
        raise MissingnessPlantError(
            f"need at least 20 cases and controls, got {len(cases)} and {len(controls)}"
        )

    dosages = [list(row) for row in matrix.dosages]
    roles = list(matrix.roles)
    draw = _draw(seed)
    used: set[int] = {matrix.causal_index}

    def take(candidates: list[int], role: str) -> int:
        index = _pick(draw, candidates, used)
        used.add(index)
        roles[index] = role
        return index

    background = [
        index
        for index, role in enumerate(roles)
        if role == "background" and index != matrix.causal_index
    ]
    if len(background) < 8:
        raise MissingnessPlantError(
            f"need at least 8 background sites, found {len(background)}"
        )

    # Spread: a deterministic 30% of the remaining background, each with its own rate.
    spread_count = max(1, round(SPREAD_SITE_FRACTION * len(background)))
    spread_ids: list[str] = []
    for _ in range(spread_count):
        index = take(background, "spread")
        rate = SPREAD_RATE_MIN + _unit(draw) * (SPREAD_RATE_MAX - SPREAD_RATE_MIN)
        _apply(
            dosages[index], _cap_called(n_samples, _mask_samples(draw, n_samples, rate))
        )
        spread_ids.append(matrix.variant_id(index))

    heavy_ids: list[str] = []
    for _ in range(HEAVY_SITE_COUNT):
        index = take(background, "heavy")
        rate = HEAVY_RATE_MIN + _unit(draw) * (HEAVY_RATE_MAX - HEAVY_RATE_MIN)
        _apply(
            dosages[index],
            _cap_called(n_samples, _mask_samples(draw, n_samples, rate)),
        )
        heavy_ids.append(matrix.variant_id(index))

    rare_candidates = [
        index
        for index in background
        if index not in used and RARE_MAC_MIN <= _mac(dosages[index]) <= RARE_MAC_MAX
    ]
    if not rare_candidates:
        # Fall back to the rarest unused background site. The manifest records
        # its MAC, so a cohort whose rarest site is outside the window is still
        # labelled and still gets missing calls.
        unused = [index for index in background if index not in used]
        rare_candidates = [min(unused, key=lambda index: _mac(dosages[index]))]
    rare_index = take(rare_candidates, "rare")
    rare_mac_before = _mac(dosages[rare_index])
    _apply(
        dosages[rare_index],
        _cap_called(n_samples, _mask_samples(draw, n_samples, 0.05)),
    )
    if _mac(dosages[rare_index]) == 0:
        raise MissingnessPlantError("rare site became monomorphic after masking")

    case_index = take(background, "differential_cases")
    case_missing = _mask_samples(draw, n_samples, DIFFERENTIAL_CASE_RATE, cases)
    case_missing |= _mask_samples(draw, n_samples, DIFFERENTIAL_CONTROL_RATE, controls)
    _apply(dosages[case_index], _cap_called(n_samples, case_missing))

    control_index = take(background, "differential_controls")
    control_missing = _mask_samples(draw, n_samples, DIFFERENTIAL_CASE_RATE, controls)
    control_missing |= _mask_samples(draw, n_samples, DIFFERENTIAL_CONTROL_RATE, cases)
    _apply(dosages[control_index], _cap_called(n_samples, control_missing))

    # Called-monomorphic: drop every sample that carries an alternate allele,
    # then drop a few reference samples so the site is missing, not absent.
    mono_index = take(background, "called_monomorphic")
    mono_missing = {
        sample for sample, dosage in enumerate(dosages[mono_index]) if dosage
    }
    ref_called = set(range(n_samples)) - mono_missing
    mono_missing |= set(sorted(ref_called)[: max(1, n_samples // 50)])
    # The alternate carriers are the role. Capping them would leave an
    # alternate allele and the site would no longer be called-monomorphic.
    # A cohort whose alternate carriers already exceed the called-genotype
    # floor fails the check below; the tree has to host a site that can.
    _apply(dosages[mono_index], mono_missing)
    if _called_alt(dosages[mono_index]) != 0:
        raise MissingnessPlantError(
            "called-monomorphic site still carries an alternate allele"
        )
    if all(dosage is None for dosage in dosages[mono_index]):
        raise MissingnessPlantError("called-monomorphic site has no called sample")
    if n_samples > CALLED_GENOTYPE_FLOOR:
        short = [
            matrix.variant_id(index)
            for index, row in enumerate(dosages)
            if n_samples - sum(dosage is None for dosage in row)
            <= CALLED_GENOTYPE_FLOOR
        ]
        if short:
            raise MissingnessPlantError(
                f"sites dropped to {CALLED_GENOTYPE_FLOOR} or fewer called "
                f"genotypes: {short}"
            )

    all_cases_index = take(background, "cases_all_missing")
    _apply(dosages[all_cases_index], _cap_called(n_samples, set(cases)))
    if any(dosages[all_cases_index][sample] is not None for sample in cases):
        raise MissingnessPlantError("cases-all-missing site still calls a case")
    if all(dosages[all_cases_index][sample] is None for sample in controls):
        raise MissingnessPlantError("cases-all-missing site dropped the controls too")

    half_index = take(background, "half_cohort")
    second_half = set(range(n_samples // 2, n_samples))
    _apply(
        dosages[half_index],
        _cap_called(
            n_samples,
            _mask_samples(draw, n_samples, HALF_COHORT_RATE, second_half),
        ),
    )
    if any(dosages[half_index][sample] is None for sample in range(n_samples // 2)):
        raise MissingnessPlantError("half-cohort site masked the first half")

    causal_missing = _cap_called(
        n_samples, _mask_samples(draw, n_samples, CAUSAL_MISSING_RATE)
    )
    _apply(dosages[matrix.causal_index], causal_missing)
    if not causal_missing:
        raise MissingnessPlantError("causal site received no missing call")

    # REGENIE step 1 refuses a site whose called dosages have zero variance
    # ("SNP has low variance (=0)"). The called-monomorphic role is that site
    # on purpose, and a spread or heavy draw can flatten another. Both stay in
    # the snapshot. The refresh leaves them out of the step-1 BED and scores
    # them in step 2, which is the comparison that asserts the written result.
    step1_excluded = [
        matrix.variant_id(index)
        for index, row in enumerate(dosages)
        if _called_variance(row) == 0.0
    ]

    chroms_touched = {matrix.chroms[index] for index in used}
    if chroms_touched != set(matrix.chroms):
        raise MissingnessPlantError(
            f"missingness did not touch every chromosome: {sorted(chroms_touched)}"
        )

    planted = GenotypeMatrix(
        sample_ids=matrix.sample_ids,
        chroms=matrix.chroms,
        positions=matrix.positions,
        refs=matrix.refs,
        alts=matrix.alts,
        dosages=tuple(tuple(row) for row in dosages),
        roles=tuple(roles),
        reference_swapped=matrix.reference_swapped,
        causal_index=matrix.causal_index,
    )
    per_site = []
    for index, row in enumerate(planted.dosages):
        missing = [sample for sample, dosage in enumerate(row) if dosage is None]
        if not missing:
            continue
        per_site.append(
            {
                "variant_id": planted.variant_id(index),
                "chrom": planted.chroms[index],
                "role": planted.roles[index],
                "n_missing": len(missing),
                "missing_rate": len(missing) / n_samples,
                "called_alt_copies": _called_alt(row),
                "called_mac": _mac(row),
                "missing_in_cases": sum(sample in cases for sample in missing),
                "missing_in_first_half": sum(
                    sample < n_samples // 2 for sample in missing
                ),
                "missing_samples": missing,
            }
        )
    manifest = {
        "seed": seed,
        "n_sites_with_missing": len(per_site),
        "n_sites": planted.n_sites,
        "spread_variant_ids": spread_ids,
        "heavy_variant_ids": heavy_ids,
        "rare_variant_id": planted.variant_id(rare_index),
        "rare_mac_before_mask": rare_mac_before,
        "differential_cases_variant_id": planted.variant_id(case_index),
        "differential_controls_variant_id": planted.variant_id(control_index),
        "called_monomorphic_variant_id": planted.variant_id(mono_index),
        "cases_all_missing_variant_id": planted.variant_id(all_cases_index),
        "half_cohort_variant_id": planted.variant_id(half_index),
        "causal_variant_id": planted.variant_id(matrix.causal_index),
        "causal_missing_count": len(causal_missing),
        "step1_excluded_zero_variance": step1_excluded,
        "sites": per_site,
    }
    return planted, manifest


def plant_phenotype_masks(
    n_samples: int,
    *,
    causal_missing: set[int],
    causal_variant_id: str,
    seed: int = MISSINGNESS_SEED ^ 0x5048_454E,
) -> PhenotypeMasks:
    """Independent per-trait masks, plus one binary mask correlated with genotype misses."""
    draw = _draw(seed)
    missing: dict[str, frozenset[int]] = {}
    for trait, rate in PHENOTYPE_RATES.items():
        chosen = _mask_samples(draw, n_samples, rate)
        if not chosen:
            raise MissingnessPlantError(f"{trait} drew an empty missing mask")
        missing[trait] = frozenset(chosen)
    correlated = "bt2"
    # The causal site is missing for about 8% of samples. Unioning those
    # misses into the phenotype mask, then filling the rest from the
    # independent draw, makes bt2 a near-copy of bt1 with a handful of extra
    # cases. REGENIE's binary level-1 fit does not converge on that phenotype
    # at 25,000 samples and writes no LOCO file. Keep the trait's own draw,
    # and add causal misses only up to that draw's count, so the correlation
    # stays a minority of the mask.
    floor = BINARY_CALLED_FLOOR
    own = set(missing[correlated])
    room = max(0, len(own) - len(own & set(causal_missing)))
    extra = [sample for sample in sorted(causal_missing) if sample not in own][:room]
    chosen = own | set(extra)
    if n_samples > floor and n_samples - len(chosen) <= floor:
        allowed_missing = n_samples - floor - 1
        causal_kept = sorted(causal_missing)[:allowed_missing]
        independent = sorted(set(missing[correlated]) - set(causal_kept))
        chosen = set(causal_kept) | set(
            independent[: allowed_missing - len(causal_kept)]
        )
    missing[correlated] = frozenset(chosen)
    if not missing[correlated]:
        raise MissingnessPlantError(f"{correlated} drew an empty missing mask")
    # The WGR comparison is REGENIE's default 5-fold, which applies above
    # 5,000 analyzed samples. A drawn mask that lands on or below that line
    # is truncated. qt2 is exempt: it is not a WGR comparison.
    if n_samples > floor:
        for trait in WGR_COMPARED_TRAITS:
            overflow = len(missing[trait]) - (n_samples - floor - 1)
            if overflow > 0:
                missing[trait] = frozenset(sorted(missing[trait])[overflow:])
            if n_samples - len(missing[trait]) <= floor:
                raise MissingnessPlantError(
                    f"{trait} called N {n_samples - len(missing[trait])} is not "
                    "above REGENIE's 5,000-sample 5-fold default"
                )
    return PhenotypeMasks(
        missing=missing,
        rates=dict(PHENOTYPE_RATES),
        correlated_trait=correlated,
        correlated_with=causal_variant_id,
    )


def apply_quantitative_mask(
    values: tuple[float, ...], missing: frozenset[int]
) -> tuple[float, ...]:
    return tuple(
        math.nan if index in missing else value for index, value in enumerate(values)
    )


def apply_binary_mask(
    labels: tuple[int, ...], missing: frozenset[int]
) -> tuple[int | None, ...]:
    return tuple(
        None if index in missing else label for index, label in enumerate(labels)
    )

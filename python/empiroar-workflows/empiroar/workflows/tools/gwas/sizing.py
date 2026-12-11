"""Pure phenotype-batch sizing and the C4 core-count walk.

No Batch access here: ``GwasPhenotypeStrategy`` rewrites only
coverage-neutral argv (``--threads``, machine-type tag/env) before the
walk submits it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal
from types import MappingProxyType
from typing import Final, NamedTuple

from empiroar.core.logs import get_logger
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.invokers.gcp.instance_selector import ResolvedInstance
from empiroar.workflows.invokers.gcp.placement import (
    PlacementCandidate,
    PlacementStrategy,
    rewrite_command_machine_type,
)
from empiroar.workflows.logs import emit_warning
from empiroar.workflows.model import ToolCommand

_logger = get_logger(__name__)

# Measured per-chromosome table. Length / chr22 half-up does not
# reproduce chr3, chr4, chr7, chr10, chr13, chr15, or chr19, so these are
# constants, not a formula. chrX and chrY are explicit because length is a
# weak proxy.
GRCH38_CHROMOSOME_MODIFIERS: Mapping[str, float] = MappingProxyType(
    {
        "chr1": 4.90,
        "chr2": 4.77,
        "chr3": 3.91,
        "chr4": 3.75,
        "chr5": 3.57,
        "chr6": 3.36,
        "chr7": 3.13,
        "chr8": 2.86,
        "chr9": 2.72,
        "chr10": 2.64,
        "chr11": 2.66,
        "chr12": 2.62,
        "chr13": 2.24,
        "chr14": 2.11,
        "chr15": 1.99,
        "chr16": 1.78,
        "chr17": 1.64,
        "chr18": 1.58,
        "chr19": 1.16,
        "chr20": 1.27,
        "chr21": 0.92,
        "chr22": 1.00,
        "chrX": 2.0,
        "chrY": 0.5,
    }
)

# Published GCP C4 machine types. ``c4_core_walk`` stays inside one variant.
C4_MACHINE_TYPES: tuple[str, ...] = (
    "c4-standard-2",
    "c4-standard-4",
    "c4-standard-8",
    "c4-standard-16",
    "c4-standard-24",
    "c4-standard-32",
    "c4-standard-48",
    "c4-standard-96",
    "c4-standard-144",
    "c4-standard-192",
    "c4-standard-288",
    "c4-highcpu-2",
    "c4-highcpu-4",
    "c4-highcpu-8",
    "c4-highcpu-16",
    "c4-highcpu-24",
    "c4-highcpu-32",
    "c4-highcpu-48",
    "c4-highcpu-96",
    "c4-highcpu-144",
    "c4-highcpu-192",
    "c4-highcpu-288",
    "c4-highmem-2",
    "c4-highmem-4",
    "c4-highmem-8",
    "c4-highmem-16",
    "c4-highmem-24",
    "c4-highmem-32",
    "c4-highmem-48",
    "c4-highmem-96",
    "c4-highmem-144",
    "c4-highmem-192",
    "c4-highmem-288",
    "c4-standard-4-lssd",
    "c4-standard-8-lssd",
    "c4-standard-16-lssd",
    "c4-standard-24-lssd",
    "c4-standard-32-lssd",
    "c4-standard-48-lssd",
    "c4-standard-96-lssd",
    "c4-standard-144-lssd",
    "c4-standard-192-lssd",
    "c4-standard-288-lssd",
    "c4-highmem-4-lssd",
    "c4-highmem-8-lssd",
    "c4-highmem-16-lssd",
    "c4-highmem-24-lssd",
    "c4-highmem-32-lssd",
    "c4-highmem-48-lssd",
    "c4-highmem-96-lssd",
    "c4-highmem-144-lssd",
    "c4-highmem-192-lssd",
    "c4-highmem-288-lssd",
)

_MACHINE_TYPE_PATTERN = re.compile(
    r"^(?P<family>[a-z0-9]+)-(?P<variant>standard|highcpu|highmem)"
    r"-(?P<vcpus>\d+)(?P<lssd>-lssd)?$"
)

_PHENOTYPES_FLAG = "--phenotypes"
_THREADS_FLAG = "--threads"
_CHROMOSOMES_FLAG = "--target-chromosomes"
_GWAS_SUBCOMMAND = "gwas"


class _MachineSpec(NamedTuple):
    family: str
    variant: str
    vcpus: int
    lssd: bool


def _parse_machine_type(machine_type: str) -> _MachineSpec:
    match = _MACHINE_TYPE_PATTERN.fullmatch(machine_type)
    if match is None:
        raise ValueError(f"Cannot parse machine type: {machine_type}")
    return _MachineSpec(
        family=match.group("family"),
        variant=match.group("variant"),
        vcpus=int(match.group("vcpus")),
        lssd=match.group("lssd") is not None,
    )


def _millibases(modifier: float) -> int:
    """Scale a modifier to an integer denom without banker's rounding.

    ``2.01 * 1000`` is not an integer in binary float, so the scale goes
    through ``Decimal`` and half-up rather than ``round``.
    """
    scaled = Decimal(str(modifier)) * 1000
    return int(scaled.to_integral_value(rounding=ROUND_HALF_UP))


def _normalize_chromosome(chromosome: str) -> str:
    if chromosome.startswith("chr"):
        return chromosome
    return f"chr{chromosome}"


def chromosome_modifier(
    chromosome: str, overrides: Mapping[str, float] | None
) -> float:
    """Return the length modifier for a chromosome, with overrides applied.

    ``1`` and ``chr1`` name the same entry. An unknown chromosome cannot be
    sized, and a modifier at or below zero would invert or zero the slice.
    A positive modifier that rounds below one millibase also zeros the
    denominator and must be rejected.
    """
    key = _normalize_chromosome(chromosome)
    if key not in GRCH38_CHROMOSOME_MODIFIERS:
        raise ValueError(f"Unknown chromosome {key}")
    modifier = GRCH38_CHROMOSOME_MODIFIERS[key]
    if overrides:
        for raw_key, value in overrides.items():
            if _normalize_chromosome(raw_key) == key:
                modifier = value
    if modifier <= 0:
        raise ValueError(f"Chromosome modifier for {key} must be > 0, got {modifier}")
    if _millibases(modifier) < 1:
        raise ValueError(
            f"Chromosome modifier for {key} must be at least one millibase, "
            f"got {modifier}"
        )
    return float(modifier)


class UnsatisfiableMinimumError(ValueError):
    """``min_phenotype_batch_size`` exceeds ``phenotypes_per_core * vcpus``.

    The facade wraps it at plan time; the placement walk treats it as a
    capacity shortfall and skips the machine.
    """


def phenotype_batch_size_for_machine(
    vcpus: int,
    phenotypes_per_core: int,
    modifier: float,
    min_batch_size: int,
) -> int:
    """Size a phenotype slice so wall time stays roughly constant.

    Half-up is ``(numer + denom // 2) // denom`` with the modifier scaled to
    millibases. Python ``round`` is banker's rounding and must not be used.
    The caller clamps to phenotypes remaining in the group; this function
    does not see the phenotype list.
    """
    if vcpus < 1:
        raise ValueError(f"vcpus must be >= 1, got {vcpus}")
    if phenotypes_per_core < 1:
        raise ValueError(f"phenotypes_per_core must be >= 1, got {phenotypes_per_core}")
    if min_batch_size < 1:
        raise ValueError(f"min_batch_size must be >= 1, got {min_batch_size}")
    if modifier <= 0:
        raise ValueError(f"Chromosome modifier must be > 0, got {modifier}")

    denom = _millibases(modifier)
    if denom < 1:
        raise ValueError(
            f"Chromosome modifier must be at least one millibase, got {modifier}"
        )
    numer = phenotypes_per_core * vcpus * 1000
    sized = (numer + denom // 2) // denom
    upper = phenotypes_per_core * vcpus
    if min_batch_size > upper:
        raise UnsatisfiableMinimumError(
            f"min_batch_size {min_batch_size} exceeds phenotypes_per_core * "
            f"vcpus ({upper})"
        )
    return min(max(sized, min_batch_size), upper)


def vcpus_for_machine(machine_type: str) -> int:
    """Parse vCPUs from ``{family}-{variant}-{vcpus}[-lssd]``."""
    return _parse_machine_type(machine_type).vcpus


# Derived from the machine list above so the tier bound cannot drift.
LARGEST_C4_VCPUS: Final[int] = max(
    vcpus_for_machine(machine_type) for machine_type in C4_MACHINE_TYPES
)


def phenotype_chunk_size_for_chromosomes(
    vcpus: int,
    phenotypes_per_core: int,
    chromosome_modifiers: Mapping[str, float] | None,
    min_batch_size: int,
    chromosomes: Sequence[str],
) -> int:
    """Size one plan-time phenotype chunk that fits ``vcpus``.

    Called once per chromosome member by the GWAS facade; raises the same
    errors as :func:`phenotype_batch_size_for_machine`, which the facade
    wraps.

    Args:
        vcpus: Sizing tier's vCPU count; the facade passes
            ``min_fallback_vcpus``.
        phenotypes_per_core: Phenotypes allocated per vCPU before the
            chromosome modifier.
        chromosome_modifiers: Optional overrides for the published
            GRCh38 modifier table; ``1`` and ``chr1`` name the same
            entry.
        min_batch_size: Lower clamp on each sized batch.
        chromosomes: Requested target chromosomes; must be non-empty.

    Returns:
        The phenotype chunk size for the given chromosomes.
    """
    return min(
        phenotype_batch_size_for_machine(
            vcpus,
            phenotypes_per_core,
            chromosome_modifier(chromosome, chromosome_modifiers),
            min_batch_size,
        )
        for chromosome in chromosomes
    )


def c4_core_walk(drawn: str, min_fallback_vcpus: int) -> tuple[str, ...]:
    """Order same-variant C4 core counts for a placement retry.

    The drawn type is first even when it is below the floor. Smaller counts
    then descend to the floor, and larger counts ascend. A highcpu draw does
    not fall through to highmem, and ``-lssd`` stays on ``-lssd``.
    """
    spec = _parse_machine_type(drawn)
    if spec.family != "c4":
        raise ValueError(f"c4 core walk only applies to c4 machine types, got {drawn}")

    siblings: list[tuple[int, str]] = []
    for member in C4_MACHINE_TYPES:
        member_spec = _parse_machine_type(member)
        if (
            member_spec.variant == spec.variant
            and member_spec.lssd == spec.lssd
            and member_spec.vcpus != spec.vcpus
        ):
            siblings.append((member_spec.vcpus, member))

    smaller = sorted(
        (
            (vcpus, member)
            for vcpus, member in siblings
            if vcpus < spec.vcpus and vcpus >= min_fallback_vcpus
        ),
        reverse=True,
    )
    larger = sorted((vcpus, member) for vcpus, member in siblings if vcpus > spec.vcpus)
    return (
        drawn,
        *(member for _, member in smaller),
        *(member for _, member in larger),
    )


def _required_flag(argv: Sequence[str], flag: str) -> str:
    value = _optional_flag(argv, flag)
    if value is None:
        raise InvalidConfigurationError(f"planned argv is missing {flag}")
    return value


def _optional_flag(argv: Sequence[str], flag: str) -> str | None:
    try:
        index = argv.index(flag)
    except ValueError:
        return None
    if index + 1 >= len(argv):
        raise InvalidConfigurationError(f"planned argv is missing a value for {flag}")
    return argv[index + 1]


def _replace_flag(argv: tuple[str, ...], flag: str, value: str) -> tuple[str, ...]:
    tokens = list(argv)
    index = tokens.index(flag)
    tokens[index + 1] = value
    return tuple(tokens)


def _configured_threads(argv: Sequence[str]) -> int | None:
    raw = _optional_flag(argv, _THREADS_FLAG)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError as error:
        raise InvalidConfigurationError(
            "planned argv --threads must be an integer"
        ) from error


def _set_threads(argv: tuple[str, ...], threads: int) -> tuple[str, ...]:
    if _THREADS_FLAG in argv:
        return _replace_flag(argv, _THREADS_FLAG, str(threads))
    tokens = list(argv)
    try:
        index = tokens.index(_GWAS_SUBCOMMAND)
    except ValueError as error:
        raise InvalidConfigurationError(
            "planned argv is missing the gwas subcommand"
        ) from error
    tokens[index:index] = [_THREADS_FLAG, str(threads)]
    return tuple(tokens)


class GwasPhenotypeStrategy(PlacementStrategy):
    """Rewrite ``--threads`` and the machine tag for same-variant C4 siblings.

    The first ranked machine is the draw; the walk stays inside that C4
    variant, and a non-C4 draw is a configuration error. ``--phenotypes``
    is carried verbatim: members that cannot fit the step's complete list
    are skipped (the draw with a warning), and if none fits the submit
    fails loudly. Capacity is non-decreasing along the walk, so every
    floor-tier-or-larger sibling fits a plan-sized chunk.
    """

    def __init__(
        self,
        *,
        phenotypes_per_core: int,
        min_phenotype_batch_size: int,
        chromosome_modifiers: Mapping[str, float] | None = None,
        min_fallback_vcpus: int = 8,
    ) -> None:
        self._phenotypes_per_core = phenotypes_per_core
        self._min_phenotype_batch_size = min_phenotype_batch_size
        self._chromosome_modifiers = (
            dict(chromosome_modifiers) if chromosome_modifiers is not None else None
        )
        self._min_fallback_vcpus = min_fallback_vcpus

    def candidates(
        self,
        command: ToolCommand,
        ranked: Sequence[ResolvedInstance],
    ) -> tuple[PlacementCandidate, ...]:
        if not ranked:
            raise InvalidConfigurationError(
                "GwasPhenotypeStrategy requires a ranked machine to draw"
            )
        draw = ranked[0]
        try:
            walk = c4_core_walk(draw.machine_type, self._min_fallback_vcpus)
        except ValueError as error:
            raise InvalidConfigurationError(str(error)) from error

        phenotypes = _required_flag(command.argv, _PHENOTYPES_FLAG).split(",")
        if not phenotypes or any(token == "" for token in phenotypes):
            raise InvalidConfigurationError(
                "planned argv --phenotypes must name at least one phenotype"
            )
        configured_threads = _configured_threads(command.argv)
        chromosome = _required_flag(command.argv, _CHROMOSOMES_FLAG).split(",")[0]
        if not chromosome:
            raise InvalidConfigurationError(
                "planned argv --target-chromosomes must name a chromosome"
            )
        try:
            modifier = chromosome_modifier(chromosome, self._chromosome_modifiers)
        except ValueError as error:
            raise InvalidConfigurationError(str(error)) from error

        records: list[PlacementCandidate] = []
        largest_capacity = 0
        largest_machine: str | None = None
        for sibling in walk:
            try:
                vcpus = vcpus_for_machine(sibling)
            except ValueError as error:
                raise InvalidConfigurationError(str(error)) from error
            try:
                capacity = phenotype_batch_size_for_machine(
                    vcpus,
                    self._phenotypes_per_core,
                    modifier,
                    self._min_phenotype_batch_size,
                )
            except UnsatisfiableMinimumError:
                # Only this error means "insufficient"; modifier math is
                # pre-validated, so capacity 0 just fails the gate below.
                capacity = 0
            if capacity > largest_capacity:
                largest_capacity = capacity
                largest_machine = sibling
            # Coverage gate: skip rather than truncate or abort mid-run;
            # floor-tier siblings always fit a plan-sized chunk.
            if len(phenotypes) > capacity:
                if sibling == draw.machine_type:
                    emit_warning(
                        _logger,
                        "skipped drawn machine %s: its sized capacity %s "
                        "cannot fit the step's complete planned phenotype "
                        "list of %s; continuing with the same-variant "
                        "floor-tier walk",
                        sibling,
                        capacity,
                        len(phenotypes),
                        extra={"event": "placement_draw_skipped"},
                    )
                continue
            threads = (
                vcpus if configured_threads is None else min(configured_threads, vcpus)
            )
            sized = ToolCommand(
                step_key=command.step_key,
                argv=_set_threads(command.argv, threads),
                env=command.env,
            )
            sized = rewrite_command_machine_type(sized, sibling)
            records.append(
                PlacementCandidate(
                    command=sized,
                    instance=ResolvedInstance(
                        machine_type=sibling,
                        disk_type=draw.disk_type,
                        weight=draw.weight,
                    ),
                    metadata={},
                )
            )
        if not records:
            largest = f" ({largest_machine})" if largest_machine is not None else ""
            raise InvalidConfigurationError(
                "the step's complete planned phenotype list of "
                f"{len(phenotypes)} exceeds every walk member's sized "
                f"capacity for {draw.machine_type}; the largest capacity "
                f"is {largest_capacity}{largest}. The plan chunk was sized "
                "at a tier above the walk: lower min_fallback_vcpus, or "
                "re-plan with the current policy"
            )
        return tuple(records)

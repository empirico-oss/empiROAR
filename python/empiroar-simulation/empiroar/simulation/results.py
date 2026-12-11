"""Typed results, mirroring what the extension returns field for field.

The conventions are the Rust side's and are consistent across all four results:
``*_path`` for a single artefact; ``rows_planned`` against ``rows_written``,
which differ only if a writer dropped rows; ``individuals`` rather than
"samples", since ploidy is 2 and a sample id names an individual; ``chroms`` for
what was written against ``plans`` for what was planned; ``reference_used`` and
``minor_allele_encoded`` as the coding claim.

Parsing is explicit -- a ``from_json`` per struct, reading named fields through
:mod:`empiroar.simulation._decode` -- rather than reflective. A reflective
decoder would accept a document missing a field this package declares and hand
back a dataclass with a plausible default in it, and a wrapper whose job is to
report what a run did must not be able to invent part of the answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from empiroar.simulation import _decode
from empiroar.simulation._decode import JsonObject
from empiroar.simulation.configs import AlleleLabelling, PlanPolicy
from empiroar.simulation.errors import SimulationResultError


def _nested(path: str, key: str) -> str:
    """The dotted path of ``key`` inside the document at ``path``."""
    return f"{path}.{key}" if path else key


@dataclass(frozen=True, slots=True)
class StepTiming:
    """One completed pipeline step and its wall-clock duration."""

    step: str
    seconds: float

    @classmethod
    def from_json(cls, raw: JsonObject, path: str = "") -> StepTiming:
        return cls(
            step=_decode.string(raw, "step", path),
            seconds=_decode.number(raw, "seconds", path),
        )


@dataclass(frozen=True, slots=True)
class StepTimings:
    """Every step of a run, in execution order.

    Measured in Rust with ``std::time::Instant`` around each phase, not by Python
    around the call: the figures exclude the JSON round trip and the GIL
    handover, which is what makes them comparable between a run driven from here
    and the same run driven from Rust.

    Steps nest and therefore overlap. ``write_chroms`` is wall-clock time for the
    whole parallel fan-out over chromosomes, while each ``write_chrom.<name>`` is
    one chromosome's own time inside it, so summing :attr:`steps` does not give
    the run's duration. The orchestrator reports that separately as
    :attr:`SimulateCohortResult.total_seconds`, and prefixes the steps it
    delegated (``ingest.write_chroms``) with the pass they came from.
    """

    steps: tuple[StepTiming, ...]

    @classmethod
    def from_json(cls, raw: JsonObject, path: str = "") -> StepTimings:
        return cls(
            steps=tuple(
                StepTiming.from_json(item, item_path)
                for item, item_path in _decode.objects(raw, "steps", path)
            )
        )

    def seconds_for(self, step: str) -> float | None:
        """The first step recorded under ``step``, or ``None`` if it did not run.

        First rather than sum, because a repeated name is a per-chromosome step
        and the caller who wants all of them should read :attr:`steps`. A step
        that did not run is absent rather than zero -- ``verify_reference`` takes
        no time when there is no reference, and reporting 0.0 for it would be
        indistinguishable from a reference check that was instantaneous.
        """
        for timing in self.steps:
            if timing.step == step:
                return timing.seconds
        return None


@dataclass(frozen=True, slots=True)
class PositionIrregularity:
    """How far site coordinates had to move to become strictly increasing bp."""

    # Sites moved past the base pair `round(position)` gave them. The 1-based
    # clamp is part of that mapping, so a site at coordinate 0.4 is not itself
    # counted -- only a later site it then collides with is.
    bumped_sites: int
    max_bump_bp: int

    @classmethod
    def from_json(cls, raw: JsonObject, path: str = "") -> PositionIrregularity:
        return cls(
            bumped_sites=_decode.integer(raw, "bumped_sites", path),
            max_bump_bp=_decode.integer(raw, "max_bump_bp", path),
        )


@dataclass(frozen=True, slots=True)
class Gaps:
    """Coordinate space the chromosome layout leaves uncovered.

    A property of the layout and the tree sequence rather than of one
    chromosome, so every plan built from one layout reports the same value.
    """

    count: int
    total_span: float

    @classmethod
    def from_json(cls, raw: JsonObject, path: str = "") -> Gaps:
        return cls(
            count=_decode.integer(raw, "count", path),
            total_span=_decode.number(raw, "total_span", path),
        )


@dataclass(frozen=True, slots=True)
class PlanIrregularities:
    """One chromosome plan's departures from a naive reading of the site table."""

    positions: PositionIrregularity
    gaps: Gaps
    multiallelic_sites: int
    # Sites that produce no rows: those with no mutations, and those whose every
    # mutation reverts to the ancestral state. Neither has an ALT for a carrier
    # bitmap to be about.
    monomorphic_sites: int
    sites_in_no_chromosome: int

    @classmethod
    def from_json(cls, raw: JsonObject, path: str = "") -> PlanIrregularities:
        return cls(
            positions=PositionIrregularity.from_json(
                _decode.obj(raw, "positions", path), _nested(path, "positions")
            ),
            gaps=Gaps.from_json(_decode.obj(raw, "gaps", path), _nested(path, "gaps")),
            multiallelic_sites=_decode.integer(raw, "multiallelic_sites", path),
            monomorphic_sites=_decode.integer(raw, "monomorphic_sites", path),
            sites_in_no_chromosome=_decode.integer(raw, "sites_in_no_chromosome", path),
        )


@dataclass(frozen=True, slots=True)
class RunIrregularities:
    """The whole run's irregularities, flattened across chromosomes."""

    bumped_sites: int
    max_bump_bp: int
    multiallelic_sites: int
    monomorphic_sites: int
    gap_count: int
    gap_total_span: float
    sites_in_no_chromosome: int

    @classmethod
    def from_json(cls, raw: JsonObject, path: str = "") -> RunIrregularities:
        return cls(
            bumped_sites=_decode.integer(raw, "bumped_sites", path),
            max_bump_bp=_decode.integer(raw, "max_bump_bp", path),
            multiallelic_sites=_decode.integer(raw, "multiallelic_sites", path),
            monomorphic_sites=_decode.integer(raw, "monomorphic_sites", path),
            gap_count=_decode.integer(raw, "gap_count", path),
            gap_total_span=_decode.number(raw, "gap_total_span", path),
            sites_in_no_chromosome=_decode.integer(raw, "sites_in_no_chromosome", path),
        )

    @property
    def is_clean(self) -> bool:
        """True when no site was moved and none was dropped.

        Multiallelic splitting is deliberately not counted against cleanliness:
        it is the specified behaviour for a multiallelic site, not a loss of
        information. Mirrors ``RunIrregularities::is_clean``.
        """
        return (
            self.bumped_sites == 0
            and self.monomorphic_sites == 0
            and self.gap_count == 0
            and self.sites_in_no_chromosome == 0
        )


@dataclass(frozen=True, slots=True)
class PlanSummary:
    """What one chromosome's plan decided, before anything was decoded."""

    chrom: str
    rows: int
    # Sites those rows came from. Differs from `rows` exactly when a site was
    # multiallelic and was split into one biallelic row per distinct ALT.
    sites: int
    individuals: int
    # The value the two passes of the reference workflow must agree on.
    fingerprint: int
    policy: PlanPolicy
    irregularities: PlanIrregularities

    @classmethod
    def from_json(cls, raw: JsonObject, path: str = "") -> PlanSummary:
        return cls(
            chrom=_decode.string(raw, "chrom", path),
            rows=_decode.integer(raw, "rows", path),
            sites=_decode.integer(raw, "sites", path),
            individuals=_decode.integer(raw, "individuals", path),
            fingerprint=_decode.integer(raw, "fingerprint", path),
            policy=_parse_policy(
                _decode.obj(raw, "policy", path), _nested(path, "policy")
            ),
            irregularities=PlanIrregularities.from_json(
                _decode.obj(raw, "irregularities", path),
                _nested(path, "irregularities"),
            ),
        )


def _parse_policy(raw: JsonObject, path: str) -> PlanPolicy:
    """Read a :class:`PlanPolicy` back out of a result document.

    Lives here rather than on ``PlanPolicy`` because that type belongs to the
    config surface: it is what a caller sends. Results echo it back so a report
    is self-describing, and the direction that has to be checked against a
    document is this one.
    """
    labelling = _decode.string(raw, "allele_labelling", path)
    try:
        parsed = AlleleLabelling(labelling)
    except ValueError as error:
        raise SimulationResultError(
            f"result field {path}.allele_labelling has unknown value {labelling!r}; "
            f"expected one of "
            f"{', '.join(repr(member.value) for member in AlleleLabelling)}"
        ) from error
    return PlanPolicy(
        allele_labelling=parsed,
        alt_major_fraction=_decode.number(raw, "alt_major_fraction", path),
        alt_major_seed=_decode.integer(raw, "alt_major_seed", path),
    )


@dataclass(frozen=True, slots=True)
class ReferenceTally:
    """How the alt-major draw actually landed.

    Worth reading rather than trusting the requested fraction: a multiallelic
    site is several rows at one base pair and one base can be the ALT of only
    one of them, so a plan full of them realises less alt-major than was asked
    for, and the declined counts say which constraint bit.
    """

    positions: int
    # Rows the draw selected, before any were declined.
    selected: int
    alt_major_positions: int
    # Selected rows whose ALT is two characters wide, which one base cannot hold.
    declined_wide_alt: int
    # Selected rows that lost to another selected row at the same position.
    declined_shared_position: int

    @classmethod
    def from_json(cls, raw: JsonObject, path: str = "") -> ReferenceTally:
        return cls(
            positions=_decode.integer(raw, "positions", path),
            selected=_decode.integer(raw, "selected", path),
            alt_major_positions=_decode.integer(raw, "alt_major_positions", path),
            declined_wide_alt=_decode.integer(raw, "declined_wide_alt", path),
            declined_shared_position=_decode.integer(
                raw, "declined_shared_position", path
            ),
        )


@dataclass(frozen=True, slots=True)
class ChromWriteSummary:
    """What one chromosome partition actually received."""

    chrom: str
    rows_written: int
    files_written: int
    # None for a chromosome the plan gave no rows.
    min_pos: int | None
    max_pos: int | None
    seconds: float

    @classmethod
    def from_json(cls, raw: JsonObject, path: str = "") -> ChromWriteSummary:
        return cls(
            chrom=_decode.string(raw, "chrom", path),
            rows_written=_decode.integer(raw, "rows_written", path),
            files_written=_decode.integer(raw, "files_written", path),
            min_pos=_decode.opt_integer(raw, "min_pos", path),
            max_pos=_decode.opt_integer(raw, "max_pos", path),
            seconds=_decode.number(raw, "seconds", path),
        )


@dataclass(frozen=True, slots=True)
class SkippedVariant:
    """One variant the reference alignment could not keep."""

    chrom: str
    pos: int
    a1: str
    a2: str
    reason: str

    @classmethod
    def from_json(cls, raw: JsonObject, path: str = "") -> SkippedVariant:
        return cls(
            chrom=_decode.string(raw, "chrom", path),
            pos=_decode.integer(raw, "pos", path),
            a1=_decode.string(raw, "a1", path),
            a2=_decode.string(raw, "a2", path),
            reason=_decode.string(raw, "reason", path),
        )


@dataclass(frozen=True, slots=True)
class ConversionReport:
    """``empiroar-convert``'s alignment report, as this pipeline received it.

    Not this package's schema: it is the report the shared writer stack produces
    for every reference-aligned convert, which is the point -- a dataset written
    from a tree sequence and one written from PLINK account for their
    orientation the same way. ``kept_by_status['Swapped']`` is the alt-major row
    count.

    The map keys are ``empiroar-convert``'s Rust enum variant names and are left
    as strings; mirroring that vocabulary as a Python enum here would put a
    second definition of it in a package that only reports what it was told.
    """

    kept_by_status: Mapping[str, int]
    skip_counts: Mapping[str, int]
    fallback_by_exception: Mapping[str, int]
    skipped_variants: tuple[SkippedVariant, ...]
    # True when more variants were skipped than `skipped_variants` records; the
    # tallies above stay complete either way.
    skipped_variants_truncated: bool
    total_input: int
    total_kept: int
    total_skipped: int

    @classmethod
    def from_json(cls, raw: JsonObject, path: str = "") -> ConversionReport:
        return cls(
            kept_by_status=_decode.counts(raw, "kept_by_status", path),
            skip_counts=_decode.counts(raw, "skip_counts", path),
            fallback_by_exception=_decode.counts(raw, "fallback_by_exception", path),
            skipped_variants=tuple(
                SkippedVariant.from_json(item, item_path)
                for item, item_path in _decode.objects(raw, "skipped_variants", path)
            ),
            skipped_variants_truncated=_decode.boolean(
                raw, "skipped_variants_truncated", path
            ),
            total_input=_decode.integer(raw, "total_input", path),
            total_kept=_decode.integer(raw, "total_kept", path),
            total_skipped=_decode.integer(raw, "total_skipped", path),
        )


def _plans(raw: JsonObject, key: str, path: str) -> tuple[PlanSummary, ...]:
    return tuple(
        PlanSummary.from_json(item, item_path)
        for item, item_path in _decode.objects(raw, key, path)
    )


def _chroms(raw: JsonObject, key: str, path: str) -> tuple[ChromWriteSummary, ...]:
    return tuple(
        ChromWriteSummary.from_json(item, item_path)
        for item, item_path in _decode.objects(raw, key, path)
    )


def _irregularities(raw: JsonObject, path: str) -> RunIrregularities:
    return RunIrregularities.from_json(
        _decode.obj(raw, "irregularities", path), _nested(path, "irregularities")
    )


def _timings(raw: JsonObject, path: str) -> StepTimings:
    return StepTimings.from_json(
        _decode.obj(raw, "timings", path), _nested(path, "timings")
    )


@dataclass(frozen=True, slots=True)
class ReferenceFromTreeResult:
    """What pass one wrote."""

    fasta_path: str
    fai_path: str
    # The plan report written beside the FASTA. Pass two reads it to check that
    # the plan it derived is the plan the reference was written from.
    report_path: str
    policy: PlanPolicy
    individuals: int
    chroms: tuple[PlanSummary, ...]
    contigs_written: int
    rows: int
    sites: int
    tally: ReferenceTally
    # Per position, not per row, which is why it can fall short of
    # `policy.alt_major_fraction` on a multiallelic-heavy plan.
    realised_alt_major_fraction: float
    irregularities: RunIrregularities
    timings: StepTimings

    @classmethod
    def from_json(cls, raw: JsonObject, path: str = "") -> ReferenceFromTreeResult:
        return cls(
            fasta_path=_decode.string(raw, "fasta_path", path),
            fai_path=_decode.string(raw, "fai_path", path),
            report_path=_decode.string(raw, "report_path", path),
            policy=_parse_policy(
                _decode.obj(raw, "policy", path), _nested(path, "policy")
            ),
            individuals=_decode.integer(raw, "individuals", path),
            chroms=_plans(raw, "chroms", path),
            contigs_written=_decode.integer(raw, "contigs_written", path),
            rows=_decode.integer(raw, "rows", path),
            sites=_decode.integer(raw, "sites", path),
            tally=ReferenceTally.from_json(
                _decode.obj(raw, "tally", path), _nested(path, "tally")
            ),
            realised_alt_major_fraction=_decode.number(
                raw, "realised_alt_major_fraction", path
            ),
            irregularities=_irregularities(raw, path),
            timings=_timings(raw, path),
        )


@dataclass(frozen=True, slots=True)
class TreesToRoarResult:
    """What pass two wrote."""

    trees_path: str
    output_path: str
    reference_fasta: str | None
    # Tier B when true: rows are oriented against the reference and some are
    # stored swapped. Tier C otherwise, with the decoder's provisional labels.
    reference_used: bool
    minor_allele_encoded: bool
    unaligned_variants: str | None
    individuals: int
    chroms: tuple[ChromWriteSummary, ...]
    plans: tuple[PlanSummary, ...]
    # Equal unless a writer dropped rows, which is why both are reported.
    rows_planned: int
    rows_written: int
    sites: int
    files_written: int
    rows_per_batch: int
    threads: int
    # Present only for a reference-aligned run.
    alignment: ConversionReport | None
    conversion_report_path: str | None
    irregularities: RunIrregularities
    timings: StepTimings

    @classmethod
    def from_json(cls, raw: JsonObject, path: str = "") -> TreesToRoarResult:
        alignment = _decode.opt_obj(raw, "alignment", path)
        return cls(
            trees_path=_decode.string(raw, "trees_path", path),
            output_path=_decode.string(raw, "output_path", path),
            reference_fasta=_decode.opt_string(raw, "reference_fasta", path),
            reference_used=_decode.boolean(raw, "reference_used", path),
            minor_allele_encoded=_decode.boolean(raw, "minor_allele_encoded", path),
            unaligned_variants=_decode.opt_string(raw, "unaligned_variants", path),
            individuals=_decode.integer(raw, "individuals", path),
            chroms=_chroms(raw, "chroms", path),
            plans=_plans(raw, "plans", path),
            rows_planned=_decode.integer(raw, "rows_planned", path),
            rows_written=_decode.integer(raw, "rows_written", path),
            sites=_decode.integer(raw, "sites", path),
            files_written=_decode.integer(raw, "files_written", path),
            rows_per_batch=_decode.integer(raw, "rows_per_batch", path),
            threads=_decode.integer(raw, "threads", path),
            alignment=(
                None
                if alignment is None
                else ConversionReport.from_json(alignment, _nested(path, "alignment"))
            ),
            conversion_report_path=_decode.opt_string(
                raw, "conversion_report_path", path
            ),
            irregularities=_irregularities(raw, path),
            timings=_timings(raw, path),
        )


@dataclass(frozen=True, slots=True)
class AddMissingnessResult:
    """What pass three wrote."""

    input_path: str
    output_path: str
    variant_rate: float
    sample_rate: float
    # `1 - (1 - variant_rate)(1 - sample_rate)`: the per-genotype probability the
    # two rates actually combine to, which is the figure a realised missing rate
    # should be compared against.
    genotype_probability: float
    seed: int
    individuals: int
    chroms: tuple[ChromWriteSummary, ...]
    rows_written: int
    files_written: int
    # Carried forward from the input rather than re-derived: the rewrite
    # preserves the stored coding, including swapped rows, verbatim.
    reference_used: bool
    minor_allele_encoded: bool
    timings: StepTimings

    @classmethod
    def from_json(cls, raw: JsonObject, path: str = "") -> AddMissingnessResult:
        return cls(
            input_path=_decode.string(raw, "input_path", path),
            output_path=_decode.string(raw, "output_path", path),
            variant_rate=_decode.number(raw, "variant_rate", path),
            sample_rate=_decode.number(raw, "sample_rate", path),
            genotype_probability=_decode.number(raw, "genotype_probability", path),
            seed=_decode.integer(raw, "seed", path),
            individuals=_decode.integer(raw, "individuals", path),
            chroms=_chroms(raw, "chroms", path),
            rows_written=_decode.integer(raw, "rows_written", path),
            files_written=_decode.integer(raw, "files_written", path),
            reference_used=_decode.boolean(raw, "reference_used", path),
            minor_allele_encoded=_decode.boolean(raw, "minor_allele_encoded", path),
            timings=_timings(raw, path),
        )


@dataclass(frozen=True, slots=True)
class SimulateCohortResult:
    """What the orchestrator ran, pass by pass."""

    trees_path: str
    # The answer to "what should I read": the masked dataset when a mask ran,
    # otherwise the ingest's output. A caller never has to branch on
    # `missingness is None` to find the dataset.
    dataset_path: str
    reference: ReferenceFromTreeResult | None
    ingest: TreesToRoarResult
    missingness: AddMissingnessResult | None
    individuals: int
    # One plan per chromosome, built once and shared by every pass that ran.
    plans: tuple[PlanSummary, ...]
    irregularities: RunIrregularities
    # Steps from every pass, prefixed by the pass that recorded them.
    timings: StepTimings
    total_seconds: float

    @classmethod
    def from_json(cls, raw: JsonObject, path: str = "") -> SimulateCohortResult:
        reference = _decode.opt_obj(raw, "reference", path)
        missingness = _decode.opt_obj(raw, "missingness", path)
        return cls(
            trees_path=_decode.string(raw, "trees_path", path),
            dataset_path=_decode.string(raw, "dataset_path", path),
            reference=(
                None
                if reference is None
                else ReferenceFromTreeResult.from_json(
                    reference, _nested(path, "reference")
                )
            ),
            ingest=TreesToRoarResult.from_json(
                _decode.obj(raw, "ingest", path), _nested(path, "ingest")
            ),
            missingness=(
                None
                if missingness is None
                else AddMissingnessResult.from_json(
                    missingness, _nested(path, "missingness")
                )
            ),
            individuals=_decode.integer(raw, "individuals", path),
            plans=_plans(raw, "plans", path),
            irregularities=_irregularities(raw, path),
            timings=_timings(raw, path),
            total_seconds=_decode.number(raw, "total_seconds", path),
        )

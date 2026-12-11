"""GWAS batching facade over the session's per-call coordinator.

``tools.gwas`` owns everything GWAS-specific the tool-agnostic
coordination layer must not know: the generated
:class:`~empiroar.core.GwasConfig` import and the GWAS batching facade.
:class:`GwasBatching` is that facade: ``GwasBatching(...).split(config)``
returns one :class:`~empiroar.workflows.batching.Steps` collection that is
handed directly to the GWAS handle's ``run``/``submit``
(``ctx.tools.gwas.run(steps)``) -- there is no execution-specific batching
keyword. The split delegates to the internal three-axis
:class:`_ChromPhenotypeBatcher` and the generic
:meth:`~empiroar.workflows.batching.ConfigBatcher.split` verification,
preserving canonical sample-set ordering, explicit axis validation,
percent-encoded bounded step keys, and the complete/disjoint coverage
check, and converts the verified batches to configs and keys plus the
``{"strategy": "gwas", "options": ...}`` provenance record. The facade
applies no multi-step config validation of its own: every complete config
schema is assumed safe for multi-step runs into one output, so no
shared-secondary-output rejection applies.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Final, cast

from pydantic import Field, StrictBool, StrictInt

from empiroar.core import GwasConfig

from empiroar.workflows.batching import (
    BatchAxis,
    ConfigBatch,
    ConfigBatcher,
    Steps,
    _encode_member_token,
    _validate_axis,
)
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.invokers.interfaces import FrozenModel
from empiroar.workflows.invokers.gcp.placement import (
    DefaultPoolStrategy,
    PlacementStrategy,
)
from empiroar.workflows.tools.gwas.sizing import (
    GwasPhenotypeStrategy,
    LARGEST_C4_VCPUS,
    UnsatisfiableMinimumError,
    phenotype_chunk_size_for_chromosomes,
)


DEFAULT_PHENOTYPES_PER_BATCH: Final[int] = 25
DEFAULT_CHROMOSOMES_PER_BATCH: Final[int] = 1
DEFAULT_SAMPLE_SETS_PER_BATCH: Final[int] = 1
DEFAULT_PHENOTYPES_PER_CORE: Final[int] = 1
DEFAULT_MIN_PHENOTYPE_BATCH_SIZE: Final[int] = 1
DEFAULT_MIN_FALLBACK_VCPUS: Final[int] = 8


class GwasBatching(FrozenModel):
    """Set how many GWAS sample sets, phenotypes, and chromosomes go in each step.

    Pass one instance to :meth:`split` with a complete ``GwasConfig`` and
    hand the returned :class:`~empiroar.workflows.batching.Steps` straight
    to the GWAS handle's ``run``/``submit``
    (``ctx.tools.gwas.run(steps)``). The defaults create a separate step
    for each sample set and chromosome, with up to 25 phenotypes in each
    step. Running one unchanged step needs no batching at all: pass the
    config itself to the handle.

    Usage:
        >>> from empiroar.core import GwasConfig
        >>> from empiroar.workflows import get_session_context
        >>> from empiroar.workflows.tools.gwas.gwas import GwasBatching
        >>> ctx = get_session_context()
        >>> steps = GwasBatching(chroms_per_batch=1).split(GwasConfig(...))
        >>> run = ctx.tools.gwas.run(steps)

    Args:
        sample_sets_per_batch: Maximum sample sets in each step; defaults to 1.
            Ignored when ``fit_batch_to_instance`` is on.
        phenotypes_per_batch: Maximum phenotypes in each step; defaults to 25.
            Ignored when ``fit_batch_to_instance`` is on.
        chroms_per_batch: Maximum chromosomes in each step; defaults to 1.
            Forced to one chromosome per step when ``fit_batch_to_instance``
            is on.
        fit_batch_to_instance: When True, size phenotype batches at plan
            time against the conservative ``min_fallback_vcpus`` vCPU tier
            -- one chunk per requested chromosome, from the published
            GRCh38 modifier table -- and emit each group's overflow as
            additional steps, so every persisted step already carries a
            complete phenotype list that fits the tier; placement then
            rewrites only coverage-neutral argv (``--threads`` and the
            machine-type tag/env) and never truncates ``--phenotypes``.
            Set ``min_fallback_vcpus`` to the smallest C4 member of the
            pool: a smaller floor yields more, under-utilized steps,
            while a tier above a pool member leaves that member unable to
            carry full chunks (skipped with a warning; a tier above the
            largest C4 machine fails at plan time). Defaults to False,
            which keeps the scalar ``phenotypes_per_batch``.
        phenotypes_per_core: Phenotypes allocated per vCPU before the
            chromosome modifier; defaults to 1. Sizes the plan-time chunk
            and the placement capacity gate, bound by
            ``phenotypes_per_core * min_fallback_vcpus``; used only when
            ``fit_batch_to_instance`` is on.
        min_phenotype_batch_size: Lower clamp on the sized chunk; defaults
            to 1. Sizes the plan-time chunk and the placement capacity
            gate; used only when ``fit_batch_to_instance`` is on. Must
            satisfy ``min_phenotype_batch_size <= phenotypes_per_core *
            min_fallback_vcpus`` when ``fit_batch_to_instance`` is on;
            otherwise ``split`` raises ``InvalidConfigurationError`` naming
            ``min_fallback_vcpus``; such policies fail at plan time.
        chromosome_modifiers: Optional overrides for the published GRCh38
            modifier table. ``1`` and ``chr1`` name the same entry.
        min_fallback_vcpus: Smallest same-variant C4 count the core walk
            will try after the draw; defaults to 8. Also the conservative
            tier the plan-time phenotype chunk is sized against when
            ``fit_batch_to_instance`` is on; a tier above the largest C4
            machine is rejected at plan time. A drawn type below this
            floor whose capacity cannot carry a step's complete list is
            skipped with a warning and the floor-tier siblings continue.

    Raises:
        ValueError: If a batch size is not a positive integer or an unknown
            option is supplied. Pydantic raises ``ValidationError``, a
            ``ValueError`` subclass.
    """

    sample_sets_per_batch: StrictInt = Field(
        default=DEFAULT_SAMPLE_SETS_PER_BATCH, gt=0
    )
    phenotypes_per_batch: StrictInt = Field(default=DEFAULT_PHENOTYPES_PER_BATCH, gt=0)
    chroms_per_batch: StrictInt = Field(default=DEFAULT_CHROMOSOMES_PER_BATCH, gt=0)
    fit_batch_to_instance: StrictBool = False
    phenotypes_per_core: StrictInt = Field(default=DEFAULT_PHENOTYPES_PER_CORE, gt=0)
    min_phenotype_batch_size: StrictInt = Field(
        default=DEFAULT_MIN_PHENOTYPE_BATCH_SIZE, gt=0
    )
    chromosome_modifiers: Mapping[str, float] | None = None
    min_fallback_vcpus: StrictInt = Field(default=DEFAULT_MIN_FALLBACK_VCPUS, gt=0)

    def placement_strategy(self) -> PlacementStrategy:
        """Return the placement walk this batching policy uses.

        Off: :class:`DefaultPoolStrategy` with the planned argv unchanged.
        On: :class:`GwasPhenotypeStrategy`.
        """
        if self.fit_batch_to_instance:
            return GwasPhenotypeStrategy(
                phenotypes_per_core=self.phenotypes_per_core,
                min_phenotype_batch_size=self.min_phenotype_batch_size,
                chromosome_modifiers=self.chromosome_modifiers,
                min_fallback_vcpus=self.min_fallback_vcpus,
            )
        return DefaultPoolStrategy()

    def split(self, config: GwasConfig) -> Steps[GwasConfig]:
        """Split one complete GWAS config into keyed steps with provenance.

        This effectively splits the config into multiple configs, each of which
        will be ran in a separate step.

        Args:
            config: The complete GWAS settings for the run; must declare
                explicit sample-set, phenotype, and chromosome members.

        Returns:
            The ordered keyed steps for the executor to run.
        """
        if not isinstance(config, GwasConfig):
            raise InvalidConfigurationError("GwasBatching.split expects a GwasConfig")

        # The strategy and key prefix resolve from the generated tool
        # descriptor -- the single identity source the executor also uses
        # for the persisted plan's tool_name -- so the facade's record
        # stays "gwas" without a duplicated hardcoded string.
        tool_name = GwasConfig.tool().name
        batches = _ChromPhenotypeBatcher(self).split(tool=tool_name, config=config)
        return Steps(
            configs=[batch.config for batch in batches],
            step_keys=[batch.step_key for batch in batches],
            provenance={
                "strategy": tool_name,
                "options": self.model_dump(mode="json"),
            },
        )


class _ChromPhenotypeBatcher(ConfigBatcher[GwasConfig]):
    """Three-axis GWAS splitter over sample set, phenotype, and chromosome.

    The three axes are hardcoded because they are the scientifically valid
    GWAS partition axes; callers cannot declare arbitrary field names. The
    base config must select explicit members for all three
    (``sample_set_config``/``phenotype_list`` files and implicit "all"
    selections are rejected as ambiguous rather than substituted).

    Sample-set chunking follows the canonical order of stable sample-set
    IDs, not a hardcoded sequence. The generated ``GwasConfig`` stores
    ``sample_set`` in a Rust ``HashMap`` whose iteration order is randomized
    per instance — it is placement-randomized even between two equivalent
    configs built from the same literal — so the unordered presentation is
    canonicalized here to keep plans deterministic across independently
    constructed equivalent configs. Exact ID-to-path pairs pass through
    verbatim; sorting applies only to chunk placement.

    When ``fit_batch_to_instance`` is on, the phenotype axis is sized at
    plan time per chromosome at the ``min_fallback_vcpus`` tier; the
    generic chunking emits the overflow as additional steps.

    The class is the batching facade's private algorithm host: it never
    persists settings and adds no validation of its own beyond the generic
    axis declarations. The generic
    :meth:`~empiroar.workflows.batching.ConfigBatcher.split` it delegates
    to verifies each emitted config's axis members against its batch's
    declared chunk and the complete, disjoint coverage of the requested
    product.
    """

    SAMPLE_SET_FIELD = "sample_set"
    PHENOTYPES_FIELD = "phenotypes"
    CHROMOSOMES_FIELD = "target_chromosomes"

    def __init__(self, batching: GwasBatching) -> None:
        """Create the splitter from one validated :class:`GwasBatching`."""
        self._batching = batching

    def axes(self, config: GwasConfig) -> tuple[BatchAxis, BatchAxis, BatchAxis]:
        values = config.to_dict()

        sample_set = values[self.SAMPLE_SET_FIELD]
        if not sample_set:
            raise InvalidConfigurationError(
                "sample_set must declare explicit ordered members; "
                "sample_set_config and configuration files do not substitute"
            )
        if values.get("sample_set_config"):
            raise InvalidConfigurationError(
                "sample_set_config is ambiguous for batching; use explicit "
                "sample_set members instead"
            )

        phenotypes = values[self.PHENOTYPES_FIELD]
        if not phenotypes:
            raise InvalidConfigurationError(
                "phenotypes must declare explicit ordered members; "
                "phenotype_list files do not substitute"
            )
        if values.get("phenotype_list"):
            raise InvalidConfigurationError(
                "phenotype_list is ambiguous for batching; use explicit "
                "phenotypes members instead"
            )

        chromosomes = values[self.CHROMOSOMES_FIELD]
        if not chromosomes:
            raise InvalidConfigurationError(
                "target_chromosomes must declare explicit ordered members; "
                "an implicit all-chromosome selection is not batchable"
            )

        phenotype_members = list(phenotypes)
        chromosome_members = list(chromosomes)
        if self._batching.fit_batch_to_instance:
            sample_set_chunk = 1
            # A tier above every C4 machine can never place its chunks; fail early.
            if self._batching.min_fallback_vcpus > LARGEST_C4_VCPUS:
                raise InvalidConfigurationError(
                    "min_fallback_vcpus "
                    f"{self._batching.min_fallback_vcpus} exceeds the "
                    f"largest C4 machine ({LARGEST_C4_VCPUS} vCPUs), so no "
                    "walk member could ever carry a chunk sized at that "
                    "tier; lower min_fallback_vcpus"
                )
            # Sized before persistence so every step's --phenotypes list
            # fits the tier; errors are wrapped to name the relation.
            try:
                phenotype_chunk = phenotype_chunk_size_for_chromosomes(
                    self._batching.min_fallback_vcpus,
                    self._batching.phenotypes_per_core,
                    self._batching.chromosome_modifiers,
                    self._batching.min_phenotype_batch_size,
                    chromosome_members,
                )
            except UnsatisfiableMinimumError as error:
                raise InvalidConfigurationError(
                    "the plan-time phenotype chunk is sized at the "
                    "min_fallback_vcpus tier "
                    f"({self._batching.min_fallback_vcpus} vCPUs), which "
                    "requires min_phenotype_batch_size <= "
                    "phenotypes_per_core * min_fallback_vcpus "
                    f"({self._batching.min_phenotype_batch_size} <= "
                    f"{self._batching.phenotypes_per_core} * "
                    f"{self._batching.min_fallback_vcpus} is not satisfied); "
                    "raise min_fallback_vcpus or phenotypes_per_core, or "
                    "lower min_phenotype_batch_size"
                ) from error
            except ValueError as error:
                raise InvalidConfigurationError(str(error)) from error
            chromosome_chunk = 1
        else:
            sample_set_chunk = self._batching.sample_sets_per_batch
            phenotype_chunk = self._batching.phenotypes_per_batch
            chromosome_chunk = self._batching.chroms_per_batch
        return (
            BatchAxis(
                self.SAMPLE_SET_FIELD,
                sorted(sample_set.items()),
                sample_set_chunk,
            ),
            BatchAxis(
                self.PHENOTYPES_FIELD,
                phenotype_members,
                phenotype_chunk,
            ),
            BatchAxis(
                self.CHROMOSOMES_FIELD,
                chromosome_members,
                chromosome_chunk,
            ),
        )

    def split(
        self, *, tool: str, config: GwasConfig
    ) -> tuple[ConfigBatch[GwasConfig], ...]:
        """Split the config, sizing each chromosome's phenotype axis separately.

        With ``fit_batch_to_instance`` off the generic Cartesian split is
        used untouched. With it on, each chromosome is split as its own
        one-chromosome group -- so ``axes`` sizes its phenotype chunk with
        its own modifier -- and the groups concatenate in chromosome
        declaration order. Whole-config axis validation runs before
        grouping; cross-group checks pin unique step keys and
        exactly-once coverage of the requested Cartesian product.

        Args:
            tool: Validated logical tool name prefixing every step key.
            config: The complete base GWAS config to split.

        Returns:
            The concatenated per-group keyed config batches in chromosome
            declaration order.
        """
        if not self._batching.fit_batch_to_instance:
            return super().split(tool=tool, config=config)
        # Per-group splits see one chromosome each, so run the generic
        # ``_validate_axis`` on the whole-config axes before grouping.
        whole = self.axes(config)
        for axis in whole:
            _validate_axis(axis)
        base = dict(config.to_dict())
        grouped_batches: list[ConfigBatch[GwasConfig]] = []
        for chromosome in base[self.CHROMOSOMES_FIELD]:
            # Each group keeps the full base with a single chromosome.
            grouped = type(config)(**{**base, self.CHROMOSOMES_FIELD: [chromosome]})
            grouped_batches.extend(super().split(tool=tool, config=grouped))
        batches = tuple(grouped_batches)
        # Cross-group checks: a grouping bug would otherwise surface only
        # as a duplicated key or a silently incomplete plan.
        seen_keys: set[str] = set()
        assigned: list[tuple[object, ...]] = []
        for batch in batches:
            if batch.step_key in seen_keys:
                raise InvalidConfigurationError(
                    f"duplicate step key {batch.step_key!r} across "
                    "chromosome groups is not allowed"
                )
            seen_keys.add(batch.step_key)
            member_lists: list[tuple[object, ...]] = []
            for axis in whole:
                member_lists.append(tuple(self._axis_members(batch.config, axis)))
            assigned.extend(itertools.product(*member_lists))
        try:
            expected = set(itertools.product(*(tuple(axis.values) for axis in whole)))
            assigned_set = set(assigned)
        except TypeError as error:
            raise InvalidConfigurationError(
                "axis members read back from derived configs must be hashable"
            ) from error
        if len(assigned) != len(assigned_set) or assigned_set != expected:
            raise InvalidConfigurationError(
                "derived batches do not cover the requested Cartesian "
                "product exactly once across chromosome groups"
            )
        return batches

    def _axis_patch(
        self, axis: BatchAxis, members: Sequence[object]
    ) -> list[object] | Mapping[str, object]:
        if axis.field == self.SAMPLE_SET_FIELD:
            pairs = cast(Sequence[tuple[str, str]], members)
            return {sample_set_id: path for sample_set_id, path in pairs}
        return list(members)

    def step_key(
        self,
        *,
        tool: str,
        chunks: Mapping[str, Sequence[object]],
        indexes: Mapping[str, range],
    ) -> str:
        sample_sets = indexes[self.SAMPLE_SET_FIELD]
        phenotypes = indexes[self.PHENOTYPES_FIELD]
        chromosomes = chunks[self.CHROMOSOMES_FIELD]
        components = [
            f"sample-sets-{sample_sets.start:04d}-{sample_sets.stop - 1:04d}",
            f"phenotypes-{phenotypes.start:04d}-{phenotypes.stop - 1:04d}",
        ]
        # Chromosome values are caller-controlled scientific data; only the
        # key rendering may encode them. Safe names stay readable verbatim
        # (chrom-01 / chroms-02-03); everything else is percent-encoded and
        # capped so keys stay bounded and path-safe.
        if len(chromosomes) == 1:
            components.append(f"chrom-{_encode_member_token(chromosomes[0])}")
        else:
            components.append(
                f"chroms-{_encode_member_token(chromosomes[0])}-"
                f"{_encode_member_token(chromosomes[-1])}"
            )
        return f"{tool}-" + "__".join(components)

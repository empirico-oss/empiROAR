"""Contract tests for deterministic generic and GWAS configuration batching.

``empiroar.workflows.batching`` provides the tool-agnostic batching
algorithm: the generic ``ConfigBatcher`` hosts the deterministic split
(consecutive chunking plus a Cartesian product over the subclasses'
declared axes). ``Steps`` is the immutable keyed step collection both
execution paths converge on: raw caller-supplied configs enter through
``Steps.from_raw`` with positional index keys, while a batching facade
constructs ``Steps`` directly so its batcher keys survive verbatim. The GWAS
batching facade (:meth:`GwasBatching.split`) is the batching surface built
on it: it splits a real ``GwasConfig`` over the sample-set, phenotype, and
chromosome axes through the internal ``_ChromPhenotypeBatcher``, must
preserve every other generated field of the source config unchanged, and
hands its ``Steps`` straight to a GWAS handle's ``run``/``submit`` with no
execution-specific batching keyword.

The call-first wrapper tests pin the session-side surface against that
same facade: a batchable GWAS spec's ``.batched(...)`` and
``planned_steps()`` must stay thin validated delegates over
:meth:`GwasBatching.split` (one parity test), with whole-value replacement
semantics on repeated ``.batched`` calls and no mutation of any earlier
spec -- the fluent chain is ergonomics over the one split implementation,
never a second splitter.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, TypeVar, cast

import pydantic
import pytest
from empiroar.core import GwasConfig
from empiroar.results import RoarDataset, WgrResults

from empiroar.workflows import InMemoryRunStateBackend, SessionContext
from empiroar.workflows.batching import (
    BatchAxis,
    ConfigBatch,
    ConfigBatcher,
    Steps,
)
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.invokers.gcp.placement import DefaultPoolStrategy
from empiroar.workflows.tools.gwas.gwas import GwasBatching, _ChromPhenotypeBatcher
from empiroar.workflows.tools.gwas.sizing import GwasPhenotypeStrategy

# The three scientifically valid GWAS batching axes. Everything else in a
# derived config must match the base config through ``to_dict()``.
AXIS_FIELDS = frozenset({"sample_set", "phenotypes", "target_chromosomes"})


def test_gwas_split_preserves_reader_provenance_on_every_step(tmp_path: Path) -> None:
    """Batch axes change selections, never the upstream artifacts' lineage.

    Args:
        tmp_path: Isolated bare-path reader locations (no engine outputs needed).
    """
    raw = RoarDataset.from_path(str(tmp_path / "raw"))
    loco_path = tmp_path / "loco"
    loco_path.mkdir()
    loco = WgrResults.from_path(str(loco_path))
    config = gwas_config(genetic_data=raw, loco_root=loco)
    expected = {
        "genetic_data": raw.__empiroar_input__(),
        "loco_root": loco.__empiroar_input__(),
    }
    steps = GwasBatching(
        sample_sets_per_batch=1, phenotypes_per_batch=1, chroms_per_batch=1
    ).split(config)
    assert len(steps) == 18
    for step in steps:
        assert step.input_provenance == expected
        assert step.genetic_data == raw.output_path
        assert step.loco_root == loco.output_path


T = TypeVar("T")


def explicit(value: T | None) -> T:
    """Assert an optional axis selection is present on a batching fixture.

    The generated ``GwasConfig`` types these three fields as optional even
    though the GWAS strategy requires explicit members; this helper pins the
    fixture's non-``None`` value for static typing without touching runtime
    behavior.
    """
    assert value is not None
    return value


def gwas_config(**overrides: Any) -> GwasConfig:
    """A complete real generated ``GwasConfig`` with mixed local/URI locations.

    Container fields, ``output``, and ``write_mode`` are all set explicitly
    so no preservation claim is untested default coverage. The shared
    unpartitioned secondary outputs stay unset by default only to keep the
    fixture minimal: the facade accepts them on multi-step runs, and the
    facade section pins that acceptance on a dedicated fixture. Local paths and
    ``gs://``/``s3://`` URIs are interleaved to pin the public string-based
    location contract.
    """
    settings: dict[str, Any] = {
        "genetic_data": "s3://fixture-bucket/genetic.roar",
        "phenotype_data": "/data/phenotypes.parquet",
        "output": "s3://fixture-bucket/out/gwas",
        "covariate_data": "/data/covariates.parquet",
        "phenotypes": ["height", "bmi", "ldl"],
        "block_size": 12345,
        "loco_root": "/data/loco",
        "loco_root_override": {"2": "/data/loco/2"},
        "firth_threshold": 0.012,
        "binary_correction": "spa",
        "spa_pthresh": 0.02,
        "firth_sparse_mac_threshold": 7,
        "fet_min_cell_count": 23,
        "always_fisher_exact": True,
        "covariate_preflight_auto_remediate": True,
        "sample_set": {
            "cohort_a": "/data/cohort_a.samples",
            "cohort_b": "gs://fixture-bucket/cohort_b.samples",
        },
        "covariates": ["age", "sex", "pc1", "pc2"],
        "write_mode": "overwrite",
        "variant_list": "/data/variants.txt",
        "target_chromosomes": ["1", "2", "3"],
        "trait_type": "quantitative",
        "working_dir": "/tmp/empiroar/gwas-fixture",
        "consistent_test_type_across_sample_sets": True,
        "consistent_test_type_mcc": 3,
        "consistent_test_type_mac": 9,
        "consistent_test_type_p_threshold": 0.5,
        "tags": ["tag-a", "tag-b"],
        "resource_profile": True,
        "resource_profile_interval": 2.5,
        "sample_id_column": "sample_id",
        "min_mac": 1,
        "min_mac_override": {"2": 5},
        "min_maf_override": {"1": 0.01},
        "max_maf_override": {"2": 100},
        "variant_list_override": {"3": "/data/variant-filter-3.txt"},
        "meta_method": "IVW_FE",
        "meta_min_cohorts": 2,
        "meta_min_mcc": 0,
        "meta_min_mac": 100,
        "meta_regression_types": "ScoreTest,FisherExact",
        "meta_require_all_cohorts": True,
        "meta_compaction_workers": 4,
        "variant_covariates": ["pc1"],
        "threads": 4,
    }
    settings.update(overrides)
    return GwasConfig(
        settings["genetic_data"],
        settings["phenotype_data"],
        settings["output"],
        **{
            key: value
            for key, value in settings.items()
            if key not in {"genetic_data", "phenotype_data", "output"}
        },
    )


@dataclass(frozen=True)
class FakeToolConfig:
    """Small immutable tool config with the generated-style constructor contract.

    ``to_dict()`` plus the constructor must be a complete round trip, exactly
    like the generated configs; every field the constructor does not take is
    exercised only as a non-axis passthrough field.
    """

    output: str
    cohorts: tuple[str, ...]
    regions: tuple[str, ...]
    write_mode: str = "error-if-exists"
    extra: str = "untouched"

    def to_dict(self) -> dict[str, Any]:
        return {
            "output": self.output,
            "cohorts": list(self.cohorts),
            "regions": list(self.regions),
            "write_mode": self.write_mode,
            "extra": self.extra,
        }


def fake_config(
    cohorts: Sequence[str] = ("c1", "c2"),
    regions: Sequence[str] = ("r1", "r2", "r3"),
    **overrides: Any,
) -> FakeToolConfig:
    settings: dict[str, Any] = {
        "output": "s3://fixture-bucket/out/fake",
        "cohorts": tuple(cohorts),
        "regions": tuple(regions),
        "write_mode": "overwrite",
        "extra": "kept",
    }
    settings.update(overrides)
    return FakeToolConfig(**settings)


class FakeBatcher(ConfigBatcher[FakeToolConfig]):
    """Tool-aware generic batcher declaring the ``cohorts``/``regions`` axes."""

    def __init__(
        self,
        *,
        cohorts_per_batch: int = 1,
        regions_per_batch: int = 1,
        key_prefix: str = "cohort",
    ) -> None:
        self._cohorts_per_batch = cohorts_per_batch
        self._regions_per_batch = regions_per_batch
        self._key_prefix = key_prefix

    def axes(self, config: FakeToolConfig) -> tuple[BatchAxis, BatchAxis]:
        return (
            BatchAxis("cohorts", list(config.cohorts), self._cohorts_per_batch),
            BatchAxis("regions", list(config.regions), self._regions_per_batch),
        )

    def step_key(
        self,
        *,
        tool: str,
        chunks: Mapping[str, Sequence[object]],
        indexes: Mapping[str, range],
    ) -> str:
        cohorts = indexes["cohorts"]
        regions = indexes["regions"]
        cohorts_part = f"{cohorts.start:04d}-{cohorts.stop - 1:04d}"
        regions_part = f"{regions.start:04d}-{regions.stop - 1:04d}"
        return f"{tool}-{self._key_prefix}ss-{cohorts_part}__regions-{regions_part}"


class FixedKeyBatcher(FakeBatcher):
    """Returns the same key for every batch, designed to collide."""

    def __init__(self, key: str) -> None:
        super().__init__()
        self._key = key

    def step_key(
        self,
        *,
        tool: str,
        chunks: Mapping[str, Sequence[object]],
        indexes: Mapping[str, range],
    ) -> str:
        return self._key


class DuplicateFieldBatcher(FakeBatcher):
    """Declares the same field name twice, which must be rejected."""

    def axes(self, config: FakeToolConfig) -> tuple[BatchAxis, BatchAxis]:
        return (
            BatchAxis("cohorts", list(config.cohorts), 1),
            BatchAxis("cohorts", list(config.regions), 1),
        )


class NoAxisBatcher(ConfigBatcher[FakeToolConfig]):
    """Declares no axes at all, which must be rejected."""

    def axes(self, config: FakeToolConfig) -> tuple[BatchAxis, ...]:
        return ()

    def step_key(
        self,
        *,
        tool: str,
        chunks: Mapping[str, Sequence[object]],
        indexes: Mapping[str, range],
    ) -> str:
        return f"{tool}-no-axes"


class TailDroppingPatchBatcher(FakeBatcher):
    """Malformed ``_axis_patch``: silently drops each regions chunk's tail.

    The source chunk declarations look complete, but every emitted config is
    missing one region, so the generic read-back coverage check must reject
    the split instead of trusting the declared chunks.
    """

    def _axis_patch(self, axis: BatchAxis, members: Sequence[object]) -> object:
        if axis.field == "regions" and len(members) > 1:
            return list(members)[:-1]
        return list(members)


class WholeAxisPatchBatcher(FakeBatcher):
    """Malformed ``_axis_patch``: every emitted config owns the full axis.

    Each config overlaps every other, so the generic read-back coverage check
    must reject the overlap instead of trusting the declared chunks.
    """

    def _axis_patch(self, axis: BatchAxis, members: Sequence[object]) -> object:
        if axis.field == "regions":
            return list(axis.values)
        return list(members)


class AliasedMembersPatchBatcher(FakeBatcher):
    """Malformed ``_axis_patch``: members not present on the source axis.

    The emitted configs own values that no chunk ever declared, so the
    read-back coverage check must reject the unexpected members.
    """

    def _axis_patch(self, axis: BatchAxis, members: Sequence[object]) -> object:
        if axis.field == "regions":
            return [f"{member}-alias" for member in members]
        return list(members)


class DuplicatedMembersPatchBatcher(FakeBatcher):
    """Malformed ``_axis_patch``: repeats members inside one emitted config."""

    def _axis_patch(self, axis: BatchAxis, members: Sequence[object]) -> object:
        if axis.field == "regions":
            return list(members) * 2
        return list(members)


class SwappedChunkPatchBatcher(FakeBatcher):
    """Malformed ``_axis_patch``: swaps region members between the chunks.

    Each emitted config still owns one complete chunk — the *wrong* one:
    chunk zero's members go to chunk one and vice versa. The emitted configs
    collectively still contain every region exactly once per cohort, so the
    aggregate complete/disjoint coverage check alone cannot see the swap;
    only per-batch correspondence (each config's members matching its own
    declared chunk) can reject it.
    """

    def _axis_patch(self, axis: BatchAxis, members: Sequence[object]) -> object:
        if axis.field != "regions":
            return list(members)
        chunks = [
            list(axis.values[start : start + axis.batch_size])
            for start in range(0, len(axis.values), axis.batch_size)
        ]
        index = chunks.index(list(members))
        swapped = chunks[0] if index == len(chunks) - 1 else chunks[index + 1]
        return list(swapped)


class ReversedChunkPatchBatcher(FakeBatcher):
    """Malformed ``_axis_patch``: reverses members inside each regions chunk.

    Reversal leaves each emitted config's member set — and therefore the
    aggregate complete/disjoint coverage — unchanged; only the within-chunk
    member order is broken, so only the ordered per-batch correspondence
    check can reject it.
    """

    def _axis_patch(self, axis: BatchAxis, members: Sequence[object]) -> object:
        if axis.field == "regions":
            return list(reversed(members))
        return list(members)


def ownership_tuples(
    steps: Steps[GwasConfig],
) -> list[tuple[str, str, str]]:
    """The ``(sample_set_id, phenotype_id, chrom)`` owners of each step, in order."""
    owners: list[tuple[str, str, str]] = []
    for config in steps:
        values = config.to_dict()
        for sample_set_id in values["sample_set"]:
            for phenotype_id in values["phenotypes"]:
                for chrom in values["target_chromosomes"]:
                    owners.append((sample_set_id, phenotype_id, chrom))
    return owners


def without_axis_flag_groups(tokens: Sequence[str]) -> list[str]:
    """argv tokens with the three batching-axis flag groups removed.

    Generated argv always renders an axis flag directly followed by its value
    (``--sample-set id=path``, ``--phenotypes a,b``, ``--target-chromosomes
    1,2``), so stripping ``flag, value`` pairs isolates exactly the axis
    patches. Comparing the remainder against the base config's remainder
    proves no other flag differs without mirroring any generated field.
    """
    axis_flags = {"--sample-set", "--phenotypes", "--target-chromosomes"}
    stripped: list[str] = []
    index = 0
    while index < len(tokens):
        if tokens[index] in axis_flags:
            index += 2
            continue
        stripped.append(tokens[index])
        index += 1
    return stripped


# --- generic ConfigBatcher algorithm ------------------------------------------


def test_generic_split_expands_axes_in_declaration_order() -> None:
    """The declared axes expand in declaration order as a Cartesian product."""
    config = fake_config(
        cohorts=("c1", "c2"),
        regions=("r1", "r2", "r3"),
    )
    batcher = FakeBatcher(cohorts_per_batch=1, regions_per_batch=2)

    batches = batcher.split(tool="fake", config=config)

    # cohorts changes slowest: (c1, r1r2), (c1, r3), (c2, r1r2), (c2, r3).
    assert [batch.step_key for batch in batches] == [
        "fake-cohortss-0000-0000__regions-0000-0001",
        "fake-cohortss-0000-0000__regions-0002-0002",
        "fake-cohortss-0001-0001__regions-0000-0001",
        "fake-cohortss-0001-0001__regions-0002-0002",
    ]
    assert [tuple(batch.config.cohorts) for batch in batches] == [
        ("c1",),
        ("c1",),
        ("c2",),
        ("c2",),
    ]
    assert [tuple(batch.config.regions) for batch in batches] == [
        ("r1", "r2"),
        ("r3",),
        ("r1", "r2"),
        ("r3",),
    ]


def test_generic_split_produces_an_odd_final_chunk_consecutively() -> None:
    """Consecutive chunking produces odd final chunks with zero-based inclusive ranges."""
    config = fake_config(cohorts=("c1",), regions=("r1", "r2", "r3"))
    batches = FakeBatcher(regions_per_batch=2).split(tool="fake", config=config)

    assert [tuple(batch.config.regions) for batch in batches] == [
        ("r1", "r2"),
        ("r3",),
    ]
    # Zero-based inclusive ranges of the odd tails.
    assert [batch.step_key for batch in batches] == [
        "fake-cohortss-0000-0000__regions-0000-0001",
        "fake-cohortss-0000-0000__regions-0002-0002",
    ]


def test_generic_split_preserves_every_non_axis_field_through_to_dict() -> None:
    """Every non-axis field is compared dynamically against ``base.to_dict()``.

    No hand-maintained field list is mirrored; the generated snapshot drives
    the comparison so any future field is covered automatically.
    """
    config = fake_config()
    base_values = config.to_dict()
    non_axis = set(base_values) - {"cohorts", "regions"}

    batches = FakeBatcher().split(tool="fake", config=config)

    for batch in batches:
        values = batch.config.to_dict()
        assert set(values) == set(base_values)
        assert {key: values[key] for key in non_axis} == {
            key: base_values[key] for key in non_axis
        }
        assert batch.config.output == "s3://fixture-bucket/out/fake"
        assert batch.config.write_mode == "overwrite"


def test_generic_split_covers_every_member_tuple_exactly_once() -> None:
    """The aggregate covers the product exactly once."""
    config = fake_config(
        cohorts=("c1", "c2"),
        regions=("r1", "r2", "r3"),
    )
    batches = FakeBatcher(cohorts_per_batch=1, regions_per_batch=2).split(
        tool="fake", config=config
    )

    assigned = [
        (cohort, region)
        for batch in batches
        for cohort in batch.config.cohorts
        for region in batch.config.regions
    ]
    assert len(assigned) == len(set(assigned))
    assert set(assigned) == set(product(config.cohorts, config.regions))


# --- coverage verification reads members out of emitted configs ----------------


@pytest.mark.parametrize(
    "batcher_factory",
    [
        lambda: TailDroppingPatchBatcher(regions_per_batch=2),
        lambda: AliasedMembersPatchBatcher(regions_per_batch=2),
        lambda: DuplicatedMembersPatchBatcher(regions_per_batch=2),
        lambda: WholeAxisPatchBatcher(regions_per_batch=2),
    ],
    ids=[
        "drops-tail-members",
        "aliases-members",
        "duplicates-members",
        "owns-whole-axis",
    ],
)
def test_generic_split_rejects_malformed_axis_patches_after_reconstruction(
    batcher_factory: Callable[[], FakeBatcher],
) -> None:
    """A patch bug must be caught on the emitted configs, not the chunks.

    Coverage is verified by reading members back out of every emitted config:
    each config's read-back members must correspond exactly — member for
    member, in order — to its batch's declared source members tuple, and the
    aggregate must still cover the product exactly once. The declared chunks
    are complete and disjoint, so a chunk-declaration-only check would pass;
    the read-back verification must reconstruct members from every emitted
    config and require them to correspond to that batch's declared source
    members before rejecting the split. A malformed ``_axis_patch`` that
    drops, duplicates, aliases, or overlaps members is rejected.
    """
    config = fake_config(cohorts=("c1",), regions=("r1", "r2", "r3"))
    with pytest.raises(InvalidConfigurationError, match="correspond"):
        batcher_factory().split(tool="fake", config=config)


def test_generic_split_rejects_axis_patch_dropping_an_entire_chunk() -> None:
    """A malformed ``_axis_patch`` that drops an entire chunk is rejected."""

    class EmptyChunkPatchBatcher(FakeBatcher):
        def _axis_patch(self, axis: BatchAxis, members: Sequence[object]) -> object:
            if axis.field == "regions":
                return []
            return list(members)

    config = fake_config(cohorts=("c1",), regions=("r1", "r2", "r3"))
    with pytest.raises(InvalidConfigurationError, match="correspond"):
        EmptyChunkPatchBatcher(regions_per_batch=2).split(tool="fake", config=config)


def test_generic_split_rejects_a_cross_batch_chunk_swap_despite_full_coverage() -> None:
    """A swap between batches leaves aggregate coverage intact, not ownership.

    The malformed patch hands each batch the *other* chunk's members, so the
    emitted member sets are still complete and disjoint as a whole; a
    global coverage check alone accepts exactly this bug. The read-back
    verification must instead prove each emitted config corresponds to its
    own declared chunk. A malformed ``_axis_patch`` that swaps chunks
    between batches is rejected.
    """
    config = fake_config(cohorts=("c1",), regions=("r1", "r2", "r3"))
    batcher = SwappedChunkPatchBatcher(regions_per_batch=2)
    axis = BatchAxis("regions", ("r1", "r2", "r3"), 2)

    # Applied to the declared chunks directly, the malformed patch still
    # emits every region exactly once overall — total coverage is preserved.
    swapped = [
        cast(list[str], batcher._axis_patch(axis, chunk))
        for chunk in (("r1", "r2"), ("r3",))
    ]
    assert sorted(member for chunk in swapped for member in chunk) == [
        "r1",
        "r2",
        "r3",
    ]

    with pytest.raises(InvalidConfigurationError, match="correspond"):
        batcher.split(tool="fake", config=config)


def test_generic_split_rejects_a_within_chunk_reversal_despite_full_coverage() -> None:
    """Reversal keeps member sets intact, so only ordered correspondence catches it.

    Reversing members inside each chunk changes no set, so the emitted
    configs cover exactly the requested product exactly once; a global
    complete/disjoint check accepts it. The read-back verification must
    compare each emitted config's members to its declared chunk including
    order. A malformed ``_axis_patch`` that reverses members inside a chunk
    is rejected.
    """
    config = fake_config(cohorts=("c1",), regions=("r1", "r2"))
    batcher = ReversedChunkPatchBatcher(regions_per_batch=2)
    axis = BatchAxis("regions", ("r1", "r2"), 2)

    # The malformed patch's set of members is unchanged — total coverage is
    # preserved under the reversal.
    emitted = cast(list[str], batcher._axis_patch(axis, ("r1", "r2")))
    assert sorted(emitted) == ["r1", "r2"]

    with pytest.raises(InvalidConfigurationError, match="correspond"):
        batcher.split(tool="fake", config=config)


@pytest.mark.parametrize("batch_size", [0, -1, -5, True, False, 1.5, "2", None])
def test_generic_split_rejects_non_positive_or_boolean_batch_sizes(
    batch_size: object,
) -> None:
    """Batch-size rejection: non-positive or boolean batch sizes are rejected."""
    with pytest.raises(InvalidConfigurationError, match="positive integer"):
        FakeBatcher(cohorts_per_batch=batch_size).split(  # type: ignore[arg-type]
            tool="fake", config=fake_config()
        )


def test_generic_split_rejects_an_axis_with_no_values() -> None:
    """Empty-selection rejection: an axis with no values is rejected."""
    with pytest.raises(InvalidConfigurationError, match="values"):
        FakeBatcher().split(tool="fake", config=fake_config(cohorts=()))


def test_generic_split_rejects_duplicate_members_within_an_axis() -> None:
    """Duplicate-member rejection: duplicate members within an axis are rejected."""
    with pytest.raises(InvalidConfigurationError, match="duplicate"):
        FakeBatcher().split(tool="fake", config=fake_config(regions=("r1", "r1")))


def test_generic_split_rejects_duplicate_axis_field_names() -> None:
    """Axis-declaration rejection: duplicate axis field names are rejected."""
    with pytest.raises(InvalidConfigurationError, match="duplicate"):
        DuplicateFieldBatcher().split(tool="fake", config=fake_config())


def test_generic_split_rejects_a_batcher_that_declares_no_axes() -> None:
    """Axis-declaration rejection: a batcher that declares no axes is rejected."""
    with pytest.raises(InvalidConfigurationError, match="at least one axis"):
        NoAxisBatcher().split(tool="fake", config=fake_config())


@pytest.mark.parametrize("key", ["", "   "])
def test_generic_split_rejects_empty_step_keys(key: str) -> None:
    with pytest.raises(InvalidConfigurationError, match="empty"):
        FixedKeyBatcher(key).split(tool="fake", config=fake_config())


def test_generic_split_rejects_duplicate_step_keys() -> None:
    """Duplicate-key rejection: duplicate step keys are rejected."""
    with pytest.raises(InvalidConfigurationError, match="duplicate step key"):
        FixedKeyBatcher("same-key").split(tool="fake", config=fake_config())


def test_generic_split_rejects_an_empty_tool_name() -> None:
    with pytest.raises(InvalidConfigurationError, match="tool"):
        FakeBatcher().split(tool="  ", config=fake_config())


def test_config_batch_is_frozen_and_immutable() -> None:
    batch = ConfigBatch(step_key="fake-single", config=fake_config())
    with pytest.raises(dataclasses.FrozenInstanceError):
        batch.step_key = "other"  # type: ignore[misc]


def test_batch_axis_is_frozen_and_immutable() -> None:
    axis = BatchAxis(field="cohorts", values=["c1"], batch_size=1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        axis.batch_size = 2  # type: ignore[misc]


# --- Steps: the immutable keyed step collection ---------------------------------


def test_steps_is_an_immutable_ordered_sequence_of_configs() -> None:
    """Iteration and indexing expose the configs; keys ride alongside.

    ``Steps`` is a read-only ``Sequence`` of the ordered configs, so the
    usual sequence protocol operations work on the configs themselves while
    :attr:`Steps.step_keys` stays a parallel ordered tuple.
    """
    first, second = fake_config(), fake_config(regions=("r9",))

    steps = Steps(
        configs=[first, second],
        step_keys=["fake-00000", "fake-00001"],
        provenance={},
    )

    assert isinstance(steps, Sequence)
    assert len(steps) == 2
    assert steps[0] is first
    assert steps[1] is second
    assert steps[-1] is second
    assert list(steps) == [first, second]
    assert list(reversed(steps)) == [second, first]
    assert first in steps
    assert fake_config(regions=("absent",)) not in steps


def test_steps_slice_returns_a_plain_configs_tuple_not_a_steps() -> None:
    """A slice yields the configs alone, never a derived ``Steps``.

    A sub-range is not a planned run: it must not inherit this value's
    keys or provenance, so slicing stays a plain tuple of configs.
    """
    configs = (
        fake_config(),
        fake_config(regions=("r9",)),
        fake_config(regions=("r8",)),
    )
    steps = Steps(
        configs=configs,
        step_keys=["a-0", "a-1", "a-2"],
        provenance={"strategy": "facade"},
    )

    sliced = steps[1:]

    assert isinstance(sliced, tuple)
    assert not isinstance(sliced, Steps)
    assert sliced == (configs[1], configs[2])


def test_steps_from_raw_assignes_ordered_positional_index_keys() -> None:
    """Raw configs enter under ``{tool}-{index:05d}`` keys with no provenance."""
    first = fake_config()
    second = fake_config(regions=("r9",))
    third = fake_config(regions=("r8",))

    steps = Steps.from_raw(tool="fake", configs=(first, second, third))

    assert steps.step_keys == ("fake-00000", "fake-00001", "fake-00002")
    assert steps.configs == (first, second, third)
    assert steps[2] is third
    assert dict(steps.provenance) == {}


def test_steps_from_raw_keys_repeated_and_equal_config_values_by_position() -> None:
    """Repeated config values keep distinct index keys.

    Keys encode position only — never config content — because a
    reversible config serialization is not a stable identity: the same
    config object repeated and independently constructed equal configs are
    all legal raw input, so only the position distinguishes them.
    """
    original = fake_config()
    equal_rebuild = fake_config()

    steps = Steps.from_raw(tool="fake", configs=(original, original, equal_rebuild))

    assert equal_rebuild == original
    assert steps.step_keys == ("fake-00000", "fake-00001", "fake-00002")
    assert steps[0] is original
    assert steps[1] is original


@pytest.mark.parametrize("tool", ["", "   ", "bad tool", "a/b", "x" * 65, "t\u00fcl"])
def test_steps_from_raw_rejects_unsafe_tool_names(tool: str) -> None:
    """The key prefix follows the same bounded safe-ASCII tool rule as before."""
    with pytest.raises(InvalidConfigurationError, match="tool"):
        Steps.from_raw(tool=tool, configs=(fake_config(),))


def test_steps_preserves_facade_batcher_keys_and_provenance() -> None:
    """Facade-created ``Steps`` carry the batcher's own keys, not index keys.

    This is exactly the construction path the GWAS batching facade takes:
    the verified batches become configs and keys plus the facade
    provenance record. The human-readable batcher keys must survive
    exactly, in order, next to their own configs, and the provenance must
    be the required JSON-compatible facade record
    ``{"strategy": "gwas", "options": ...}``.
    """
    traits = [f"trait_{index:04d}" for index in range(205)]
    config = gwas_config(phenotypes=traits, target_chromosomes=["01", "02", "03"])
    batching = GwasBatching(
        sample_sets_per_batch=1,
        phenotypes_per_batch=100,
        chroms_per_batch=2,
    )

    steps = batching.split(config)

    assert steps.step_keys == tuple(
        f"gwas-sample-sets-{sample_range}__phenotypes-{trait_range}__{chrom_suffix}"
        for sample_range in ("0000-0000", "0001-0001")
        for trait_range in ("0000-0099", "0100-0199", "0200-0204")
        for chrom_suffix in ("chroms-01-02", "chrom-03")
    )
    assert steps.configs == tuple(steps)
    expected_axes = [
        ({sample_id: path}, trait_chunk, chromosomes)
        for sample_id, path in sorted(config.sample_set.items())
        for trait_chunk in (traits[:100], traits[100:200], traits[200:])
        for chromosomes in (["01", "02"], ["03"])
    ]
    assert [
        (derived.sample_set, derived.phenotypes, derived.target_chromosomes)
        for derived in steps
    ] == expected_axes

    base_values = config.to_dict()
    non_axis = base_values.keys() - AXIS_FIELDS
    for derived in steps:
        values = derived.to_dict()
        assert {key: values[key] for key in non_axis} == {
            key: base_values[key] for key in non_axis
        }
    provenance = dict(steps.provenance)
    assert provenance == {
        "strategy": "gwas",
        "options": {
            "sample_sets_per_batch": 1,
            "phenotypes_per_batch": 100,
            "chroms_per_batch": 2,
            "fit_batch_to_instance": False,
            "phenotypes_per_core": 1,
            "min_phenotype_batch_size": 1,
            "chromosome_modifiers": None,
            "min_fallback_vcpus": 8,
        },
    }
    # The record is JSON-compatible data, exactly as the v2 plan persists
    # it. The owned provenance is read-only at every depth, so the nested
    # options mapping is rendered to a plain dict before the round trip.
    options_record = cast(Mapping[str, Any], provenance["options"])
    plain = {
        "strategy": provenance["strategy"],
        "options": dict(options_record),
    }
    assert json.loads(json.dumps(plain)) == plain


@pytest.mark.parametrize(
    "key",
    [
        "",
        "   ",
        ".",
        "..",
        "a/b",
        "a\\b",
        "key with space",
        "tab\tkey",
        "\u043a\u043b\u044e\u0447",
        "x" * 257,
        42,
        None,
    ],
)
def test_steps_rejects_unsafe_step_keys(key: object) -> None:
    """Every key passes ``_validate_step_key``: non-empty, bounded, path-safe."""
    with pytest.raises(InvalidConfigurationError, match="step key"):
        Steps(
            configs=(fake_config(),),
            step_keys=(key,),  # type: ignore[arg-type]
            provenance={},
        )


def test_steps_accepts_a_key_at_the_length_bound() -> None:
    maximal = "k" * 256
    steps = Steps(
        configs=(fake_config(),),
        step_keys=(maximal,),
        provenance={},
    )
    assert steps.step_keys == (maximal,)


def test_steps_rejects_duplicate_step_keys() -> None:
    with pytest.raises(InvalidConfigurationError, match="duplicate step key"):
        Steps(
            configs=(fake_config(), fake_config(regions=("r9",))),
            step_keys=("same-key", "same-key"),
            provenance={},
        )


def test_steps_rejects_unpaired_configs_and_keys() -> None:
    """Every config must be paired with exactly one key, and vice versa."""
    for step_keys in ((), ("only-one",)):
        with pytest.raises(InvalidConfigurationError, match="exactly one step key"):
            Steps(
                configs=(fake_config(), fake_config(regions=("r9",))),
                step_keys=step_keys,
                provenance={},
            )
    with pytest.raises(InvalidConfigurationError, match="exactly one step key"):
        Steps(configs=(), step_keys=("dangling",), provenance={})


def test_steps_permits_empty_and_defers_rejection_to_executor_preflight() -> None:
    """An empty ``Steps`` is a legal value; the executor preflight rejects it.

    Empty-input rejection belongs to the executor boundary — the same
    place that normalizes a bare config to a one-element sequence — and
    the persisted-plan validator independently requires at least one
    step, so the value container itself stays permissive rather than
    guessing whether a single value is one config or a sequence of fields.
    """
    empty = Steps(configs=(), step_keys=(), provenance={})

    assert len(empty) == 0
    assert not empty
    assert empty.configs == ()
    assert empty.step_keys == ()
    assert list(empty) == []

    raw_empty = Steps.from_raw(tool="gwas", configs=[])

    assert len(raw_empty) == 0
    assert raw_empty.step_keys == ()
    assert dict(raw_empty.provenance) == {}


def test_steps_owns_its_provenance_against_source_mutation() -> None:
    """Provenance is deep-copied into read-only form at construction.

    Neither a later mutation of the source mapping nor of a nested
    container it aliased can reach the constructed value.
    """
    options = {"chroms_per_batch": 1}
    source = {"strategy": "gwas", "options": options}

    steps = Steps(
        configs=(fake_config(),),
        step_keys=("gwas-00000",),
        provenance=source,
    )

    source["extra"] = "mutation"
    options["chroms_per_batch"] = 99

    assert dict(steps.provenance) == {
        "strategy": "gwas",
        "options": {"chroms_per_batch": 1},
    }


def test_steps_provenance_is_read_only_at_every_depth() -> None:
    steps = Steps(
        configs=(fake_config(),),
        step_keys=("gwas-00000",),
        provenance={"strategy": "gwas", "options": {"chroms_per_batch": 1}},
    )

    with pytest.raises(TypeError):
        steps.provenance["strategy"] = "wgr"  # type: ignore[index]
    with pytest.raises(TypeError):
        steps.provenance["options"]["chroms_per_batch"] = 2  # type: ignore[index]


@pytest.mark.parametrize(
    "provenance",
    [
        {1: "non-string key"},
        {"set": {"not", "json"}},
        {"object": object()},
        {"nan": float("nan")},
        {"infinite": float("inf")},
        None,
        ["not", "a", "mapping"],
    ],
)
def test_steps_rejects_non_json_provenance(provenance: object) -> None:
    """Provenance follows the persisted plan's JSON contract fail-closed."""
    with pytest.raises(InvalidConfigurationError, match="provenance"):
        Steps(
            configs=(fake_config(),),
            step_keys=("fake-00000",),
            provenance=provenance,  # type: ignore[arg-type]
        )


def test_steps_is_frozen_against_attribute_and_item_assignment() -> None:
    steps = Steps(
        configs=(fake_config(),),
        step_keys=("fake-00000",),
        provenance={},
    )

    with pytest.raises(AttributeError):
        steps.configs = ()  # type: ignore[misc]
    with pytest.raises(AttributeError):
        steps.step_keys = ()  # type: ignore[misc]
    with pytest.raises(AttributeError):
        steps.provenance = {}  # type: ignore[misc]
    with pytest.raises(TypeError):
        steps[0] = fake_config()  # type: ignore[index]
    with pytest.raises(AttributeError):
        steps.step_keys.append("x")  # type: ignore[attr-defined]


def test_steps_owns_its_configs_and_keys_against_source_mutation() -> None:
    configs = [fake_config(), fake_config(regions=("r9",))]
    step_keys = ["fake-00000", "fake-00001"]

    steps = Steps(configs=configs, step_keys=step_keys, provenance={})

    configs.append(fake_config(regions=("r8",)))
    step_keys.append("fake-00002")
    step_keys[0] = "mutated"

    assert len(steps) == 2
    assert steps.step_keys == ("fake-00000", "fake-00001")


def test_steps_equality_compares_contents_and_rejects_foreign_types() -> None:
    first = fake_config()
    second = fake_config(regions=("r9",))
    one = Steps(
        configs=(first, second),
        step_keys=["a-0", "a-1"],
        provenance={"strategy": "gwas"},
    )
    same = Steps(
        configs=(first, second),
        step_keys=["a-0", "a-1"],
        provenance={"strategy": "gwas"},
    )
    different_key = Steps(
        configs=(first, second),
        step_keys=["a-0", "b-1"],
        provenance={"strategy": "gwas"},
    )

    assert one == same
    assert not one == different_key
    assert one != different_key
    assert one != (first, second)


def test_steps_rejects_a_bare_config_as_configs() -> None:
    """A bare config is normalized at the executor boundary, never iterated.

    Passing a single config where the ordered sequence belongs must fail
    as a configuration error naming the sequence contract — never by
    iterating the config's fields or guessing the caller's intent.
    """
    with pytest.raises(InvalidConfigurationError, match="sequence"):
        Steps.from_raw(tool="gwas", configs=gwas_config())  # type: ignore[arg-type]

    with pytest.raises(InvalidConfigurationError, match="sequence"):
        Steps(
            configs=gwas_config(),  # type: ignore[arg-type]
            step_keys=("gwas-00000",),
            provenance={},
        )


@pytest.mark.parametrize("configs", ["config-as-string", b"config-as-bytes"])
def test_steps_rejects_string_containers_as_configs(configs: object) -> None:
    """Strings are character sequences, not config sequences.

    A string (or bytes value) where the configs sequence belongs is
    rejected by name instead of exploding into per-character steps.
    """
    with pytest.raises(InvalidConfigurationError, match="sequence"):
        Steps.from_raw(tool="gwas", configs=configs)  # type: ignore[arg-type]


def test_steps_rejects_a_string_as_the_step_keys_container() -> None:
    with pytest.raises(InvalidConfigurationError, match="sequence"):
        Steps(
            configs=(fake_config(),),
            step_keys="fake-00000",  # type: ignore[arg-type]
            provenance={},
        )


# --- GwasBatching options DTO ---------------------------------------------------


@pytest.mark.parametrize(
    ("size_field", "value", "message"),
    [
        ("sample_sets_per_batch", 0, "greater than 0"),
        ("sample_sets_per_batch", -1, "greater than 0"),
        ("sample_sets_per_batch", True, "valid integer"),
        ("sample_sets_per_batch", 2.5, "valid integer"),
        ("sample_sets_per_batch", 2.0, "valid integer"),
        ("phenotypes_per_batch", 0, "greater than 0"),
        ("phenotypes_per_batch", -100, "greater than 0"),
        ("phenotypes_per_batch", False, "valid integer"),
        ("chroms_per_batch", 0, "greater than 0"),
        ("chroms_per_batch", -1, "greater than 0"),
        ("chroms_per_batch", True, "valid integer"),
        ("chroms_per_batch", "3", "valid integer"),
        ("phenotypes_per_core", 0, "greater than 0"),
        ("min_phenotype_batch_size", 0, "greater than 0"),
        ("min_fallback_vcpus", 0, "greater than 0"),
    ],
)
def test_gwas_batching_rejects_bad_batch_sizes_at_construction(
    size_field: str, value: object, message: str
) -> None:
    """Batch-size rejection at construction: bad batch sizes are rejected when the DTO is built.

    Strict typing keeps the contract exact: booleans and non-integral numbers
    are rejected rather than coerced, and every size must be a positive
    integer. ``pydantic.ValidationError`` subclasses ``ValueError``, so callers
    that catch ``ValueError`` on construction keep working.
    """
    with pytest.raises(pydantic.ValidationError, match=message):
        GwasBatching(**{size_field: value})  # type: ignore[arg-type]


def test_gwas_batching_rejects_unexpected_fields() -> None:
    """Unknown fields are rejected rather than silently ignored.

    Unexpected constructor arguments are rejected: ``extra="forbid"`` raises
    a ``pydantic.ValidationError`` so a misspelled option cannot silently
    fall back to its default.
    """
    with pytest.raises(
        pydantic.ValidationError, match="Extra inputs are not permitted"
    ):
        GwasBatching(sample_set_per_batch=2)  # type: ignore[call-arg]


def test_gwas_batching_defaults_match_one_sample_set_and_chromosome_per_batch() -> None:
    assert GwasBatching() == GwasBatching(
        sample_sets_per_batch=1,
        phenotypes_per_batch=25,
        chroms_per_batch=1,
        fit_batch_to_instance=False,
        phenotypes_per_core=1,
        min_phenotype_batch_size=1,
        chromosome_modifiers=None,
        min_fallback_vcpus=8,
    )


def test_gwas_batching_is_frozen() -> None:
    with pytest.raises(pydantic.ValidationError, match="Instance is frozen"):
        GwasBatching().chroms_per_batch = 2  # type: ignore[misc]


def test_gwas_batching_serializes_to_a_json_compatible_mapping() -> None:
    """The persisted facade provenance options are the model's JSON dump.

    ``model_dump(mode="json")`` is the exact serialization the plan's
    ``provenance["options"]`` mapping records for a GWAS-facade-split run,
    so it must stay a plain JSON-compatible field mapping.
    """
    batching = GwasBatching(
        sample_sets_per_batch=2, phenotypes_per_batch=7, chroms_per_batch=3
    )

    dumped = batching.model_dump(mode="json")

    assert dumped == {
        "sample_sets_per_batch": 2,
        "phenotypes_per_batch": 7,
        "chroms_per_batch": 3,
        "fit_batch_to_instance": False,
        "phenotypes_per_core": 1,
        "min_phenotype_batch_size": 1,
        "chromosome_modifiers": None,
        "min_fallback_vcpus": 8,
    }
    assert json.loads(json.dumps(dumped)) == dumped


# --- GwasBatching facade split ---------------------------------------------------


def gwas_plan(config: GwasConfig, batching: GwasBatching) -> Steps[GwasConfig]:
    """Resolve steps through the GWAS batching facade's public split surface."""
    return batching.split(config)


def test_facade_split_returns_the_verified_batcher_batches_as_steps() -> None:
    """The facade is the verified batcher batches plus facade provenance.

    ``GwasBatching.split`` must reuse the internal three-axis
    ``_ChromPhenotypeBatcher`` and the generic
    :meth:`~empiroar.workflows.batching.ConfigBatcher.split` verification
    rather than a second split implementation: the facade's configs and
    keys are exactly the batcher's verified batches, converted to a
    :class:`~empiroar.workflows.batching.Steps` collection.
    """
    config = gwas_config()
    batching = GwasBatching(
        sample_sets_per_batch=1,
        phenotypes_per_batch=2,
        chroms_per_batch=1,
    )
    batches = _ChromPhenotypeBatcher(batching).split(tool="gwas", config=config)

    steps = batching.split(config)

    assert steps.step_keys == tuple(batch.step_key for batch in batches)
    assert len(steps) == len(batches)
    for derived, batch in zip(steps, batches):
        # The generated GwasConfig compares by identity, so the reuse
        # proof compares the generated projections of each independently
        # derived config (dict equality is content equality, independent
        # of the randomized HashMap presentation order).
        assert derived.sample_set == batch.config.sample_set
        assert derived.phenotypes == batch.config.phenotypes
        assert derived.target_chromosomes == batch.config.target_chromosomes


def test_facade_split_rejects_a_non_gwas_config() -> None:
    """A wrong config type fails before any axis work.

    The facade is called directly by users, not behind a spec executor that
    already validated the config type, so ``split`` owns its input check:
    a non-``GwasConfig`` value is rejected as a configuration error naming
    the expected type, never as a ``KeyError`` from axis reading.
    """
    with pytest.raises(InvalidConfigurationError, match="GwasConfig"):
        GwasBatching().split(object())  # type: ignore[arg-type]


def test_facade_split_allows_shared_secondary_outputs_on_multi_step_plans() -> None:
    """The facade accepts shared secondary outputs on multi-step plans.

    ``resource_profile_output_timeseries`` and ``meta_output_dir`` are
    unpartitioned outputs that several native processes would share. The
    facade assumes every complete config schema is safe for multi-step runs
    into one output, so it splits such
    a config without rejecting it and every derived step keeps the fields.
    """
    config = gwas_config(
        resource_profile_output_timeseries="/data/secondary/timeseries",
        meta_output_dir="/data/secondary/meta",
    )

    steps = GwasBatching(chroms_per_batch=1).split(config)

    assert len(steps) > 1
    for derived in steps:
        values = derived.to_dict()
        assert values["resource_profile_output_timeseries"] == (
            "/data/secondary/timeseries"
        )
        assert values["meta_output_dir"] == "/data/secondary/meta"


def test_facade_split_with_whole_axis_chunks_is_one_unchanged_analysis_step() -> None:
    """No-split: chunk sizes covering every axis yield exactly one step.

    A facade whose batch sizes swallow each whole axis yields one step carrying
    the batcher's single-chunk key -- never the raw positional index key and
    never a ``gwas-single`` singleton -- and one derived config owning every
    member of every axis.
    """
    config = gwas_config()  # 2 sample sets, 3 phenotypes, 3 chromosomes.

    steps = GwasBatching(
        sample_sets_per_batch=2,
        phenotypes_per_batch=3,
        chroms_per_batch=3,
    ).split(config)

    assert len(steps) == 1
    assert steps.step_keys == (
        "gwas-sample-sets-0000-0001__phenotypes-0000-0002__chroms-1-3",
    )
    derived = steps[0]
    assert sorted(explicit(derived.sample_set).items()) == sorted(
        explicit(config.sample_set).items()
    )
    assert explicit(derived.phenotypes) == explicit(config.phenotypes)
    assert explicit(derived.target_chromosomes) == explicit(config.target_chromosomes)
    assert derived.output == config.output
    assert derived.write_mode == config.write_mode


def test_sample_set_chunks_follow_canonical_stable_id_order_and_keep_paths() -> None:
    """Sample-set chunks follow a canonical, stable-ID-ordered chunk order."""
    config = gwas_config(
        sample_set={
            "zulu": "/data/zulu.samples",
            "alpha": "gs://fixture-bucket/alpha.samples",
        },
        phenotypes=["height"],
        target_chromosomes=["1"],
    )
    steps = gwas_plan(
        config,
        GwasBatching(
            sample_sets_per_batch=1,
            phenotypes_per_batch=100,
            chroms_per_batch=1,
        ),
    )

    # The generated GwasConfig re-randomizes its internal HashMap order per
    # instance, so "mapping order" is not reproducible across equivalent
    # configs; the split canonicalizes to stable-ID order instead. The
    # exact ID-to-path pairs (local path or URI) survive verbatim.
    by_id = sorted(config.to_dict()["sample_set"].items())
    assert by_id == [
        ("alpha", "gs://fixture-bucket/alpha.samples"),
        ("zulu", "/data/zulu.samples"),
    ]
    assert [list(explicit(derived.sample_set)) for derived in steps] == [
        [by_id[0][0]],
        [by_id[1][0]],
    ]
    assert steps[0].sample_set == dict(by_id[:1])
    assert steps[1].sample_set == dict(by_id[1:])
    assert steps[0].sample_set == {by_id[0][0]: by_id[0][1]}
    assert steps[1].sample_set == {by_id[1][0]: by_id[1][1]}


def test_equivalent_independently_constructed_configs_batch_identically() -> None:
    """Repeated, independently built configs must yield one deterministic plan.

    Equivalent ``GwasConfig`` objects constructed independently (whose
    generated Rust ``HashMap`` iteration order is randomized per instance)
    batch identically. Each construction hands the generated GwasConfig a
    fresh randomized Rust HashMap; the equivalent-config key-to-member
    mapping must not vary with that randomization. The four literal
    orderings rotate across repetitions so equivalent inputs arrive under
    adversarial construction orders.
    """
    contents = [
        ("alpha", "/data/alpha.samples"),
        ("bravo", "gs://fixture-bucket/bravo.samples"),
        ("charlie", "/data/charlie.samples"),
        ("delta", "/data/delta.samples"),
    ]
    orderings: list[dict[str, str]] = [
        dict(contents),
        dict(sorted(contents)),
        dict(reversed(contents)),
        dict([contents[2], contents[3], contents[0], contents[1]]),
    ]
    batching = GwasBatching(
        sample_sets_per_batch=1,
        phenotypes_per_batch=1,
        chroms_per_batch=1,
    )
    reference_keys: list[str] | None = None
    reference_members: dict[str, dict[str, Any]] | None = None
    for repetition in range(12):
        config = gwas_config(sample_set=orderings[repetition % len(orderings)])
        steps = gwas_plan(config, batching)
        keys = list(steps.step_keys)
        members = {
            step_key: derived.to_dict()
            for step_key, derived in zip(steps.step_keys, steps)
        }
        if reference_keys is None:
            reference_keys = keys
            reference_members = members
            # The first repetition also pins the canonical member placement:
            # the first (zero-index) sample-set chunk owns the
            # lexicographically first sample-set ID, with its path verbatim.
            first = steps[0]
            assert list(explicit(first.sample_set)) == ["alpha"]
            assert explicit(first.sample_set)["alpha"] == "/data/alpha.samples"
            assert keys[0].startswith("gwas-sample-sets-0000-0000__")
        else:
            assert keys == reference_keys
            assert members == reference_members


def test_sample_set_chunks_are_canonical_so_plans_do_not_depend_on_map_randomness() -> (
    None
):
    config = gwas_config(
        sample_set={
            "cohort_b": "/data/cohort_b.samples",
            "cohort_a": "/data/cohort_a.samples",
        },
        phenotypes=["height"],
        target_chromosomes=["1"],
    )
    steps = gwas_plan(
        config,
        GwasBatching(
            sample_sets_per_batch=1,
            phenotypes_per_batch=100,
            chroms_per_batch=1,
        ),
    )

    # cohort_a sorts before cohort_b regardless of the randomized HashMap
    # presentation, so the zero-index sample-set chunk is deterministic.
    assert [list(explicit(derived.sample_set)) for derived in steps] == [
        ["cohort_a"],
        ["cohort_b"],
    ]
    assert list(steps.step_keys) == [
        "gwas-sample-sets-0000-0000__phenotypes-0000-0000__chrom-1",
        "gwas-sample-sets-0001-0001__phenotypes-0000-0000__chrom-1",
    ]


def test_every_step_owns_exactly_the_requested_partition_tuples_once() -> None:
    """Steps cover the ``(sample_set_id, phenotype_id, chrom)`` space exactly once."""
    config = gwas_config()
    steps = gwas_plan(
        config,
        GwasBatching(
            sample_sets_per_batch=1,
            phenotypes_per_batch=2,
            chroms_per_batch=1,
        ),
    )

    owners = ownership_tuples(steps)
    expected = set(
        product(
            explicit(config.sample_set),
            explicit(config.phenotypes),
            explicit(config.target_chromosomes),
        )
    )
    assert len(owners) == len(set(owners))
    assert set(owners) == expected
    # 12 steps, but 2 x 3 x 3 = 18 owned partition tuples: every tuple is
    # assigned exactly once and coverage is complete.
    assert len(steps) == 12
    assert len(owners) == len(expected) == 18


def test_derived_configs_are_complete_constructor_round_trips() -> None:
    """Derived configs reconstruct through the generated ``to_dict()``/constructor round trip."""
    config = gwas_config()
    steps = gwas_plan(
        config,
        GwasBatching(
            sample_sets_per_batch=1,
            phenotypes_per_batch=2,
            chroms_per_batch=1,
        ),
    )

    for derived in steps:
        assert isinstance(derived, GwasConfig)
        rebuilt = GwasConfig(**derived.to_dict())
        assert rebuilt.to_cli_tokens() == derived.to_cli_tokens()


def test_generated_argv_differs_only_in_the_three_axis_flag_groups() -> None:
    """Generated argv changes are confined to the patched axis flags.

    No workflow flag formatter exists or is needed.
    """
    config = gwas_config()
    base_tokens = config.to_cli_tokens()
    steps = gwas_plan(
        config,
        GwasBatching(
            sample_sets_per_batch=1,
            phenotypes_per_batch=2,
            chroms_per_batch=1,
        ),
    )

    base_without_axes = without_axis_flag_groups(base_tokens)
    for derived in steps:
        tokens = derived.to_cli_tokens()
        # Only the generated axis flags may differ; nothing else changes, so
        # no workflow-side flag formatter exists or is consulted.
        assert without_axis_flag_groups(tokens) == base_without_axes
        assert tokens.count("--sample-set") == len(explicit(derived.sample_set))
        phenotype_token = tokens[tokens.index("--phenotypes") + 1]
        assert phenotype_token == ",".join(explicit(derived.phenotypes))
        chromosome_token = tokens[tokens.index("--target-chromosomes") + 1]
        assert chromosome_token == ",".join(explicit(derived.target_chromosomes))
        sample_sets = explicit(derived.sample_set)
        first_sample_set_id = next(iter(sample_sets))
        assert f"{first_sample_set_id}={sample_sets[first_sample_set_id]}" in tokens


def test_splitting_does_not_mutate_the_source_config_or_its_containers() -> None:
    config = gwas_config()
    before = config.to_dict()

    gwas_plan(
        config,
        GwasBatching(
            sample_sets_per_batch=1,
            phenotypes_per_batch=2,
            chroms_per_batch=1,
        ),
    )

    assert config.to_dict() == before


def test_local_and_uri_locations_stay_strings_throughout_batching() -> None:
    """Local and object-store URI location strings survive unchanged.

    The public location API stays string-based.
    """
    config = gwas_config()
    steps = gwas_plan(
        config,
        GwasBatching(
            sample_sets_per_batch=1,
            phenotypes_per_batch=100,
            chroms_per_batch=2,
        ),
    )

    for derived in steps:
        assert isinstance(derived.genetic_data, str)
        assert isinstance(derived.output, str)
        assert all(
            isinstance(path, str) for path in explicit(derived.sample_set).values()
        )
        assert all(isinstance(member, str) for member in explicit(derived.phenotypes))
        assert all(
            isinstance(chrom, str) for chrom in explicit(derived.target_chromosomes)
        )


def test_batched_step_keys_are_pinned() -> None:
    """A representative batched config keeps producing byte-identical keys."""
    config = gwas_config(
        sample_set={"cohort": "/data/cohort.samples"},
        phenotypes=["height", "bmi", "ldl"],
        target_chromosomes=["1", "2"],
    )
    batches = gwas_plan(
        config,
        GwasBatching(
            sample_sets_per_batch=1,
            phenotypes_per_batch=2,
            chroms_per_batch=2,
        ),
    )
    assert list(batches.step_keys) == [
        "gwas-sample-sets-0000-0000__phenotypes-0000-0001__chroms-1-2",
        "gwas-sample-sets-0000-0000__phenotypes-0002-0002__chroms-1-2",
    ]


# --- bounded, path-safe step keys ---------------------------------------------


@pytest.mark.parametrize(
    ("chromosome", "encoded_token"),
    [
        ("../data/secret", "%2E%2E%2Fdata%2Fsecret"),
        ("..", "%2E%2E"),
        (".", "%2E"),
        ("a/b", "a%2Fb"),
        ("a\\b", "a%5Cb"),
        ("chr 1", "chr%201"),
        ("chr\t1", "chr%091"),
        ("\u2169", "%E2%85%A9"),
    ],
)
def test_step_keys_encode_unsafe_chromosome_values_deterministically(
    chromosome: str, encoded_token: str
) -> None:
    """Traversal, separators, whitespace, and Unicode never ride into keys raw.

    Chromosome values embedded in keys are deterministically percent-encoded
    (the scientific config values stay untouched); the scientific value still
    reaches the derived config verbatim, and only the key rendering is
    percent-encoded, so keys stay bounded, path-safe, and reversible without
    mutating caller data.
    """
    config = gwas_config(
        sample_set={"cohort": "/data/cohort.samples"},
        phenotypes=["height"],
        target_chromosomes=[chromosome],
    )
    steps = gwas_plan(
        config,
        GwasBatching(
            sample_sets_per_batch=1,
            phenotypes_per_batch=100,
            chroms_per_batch=1,
        ),
    )

    assert len(steps) == 1
    assert steps.step_keys == (
        f"gwas-sample-sets-0000-0000__phenotypes-0000-0000__chrom-{encoded_token}",
    )
    assert explicit(steps[0].target_chromosomes) == [chromosome]


def test_step_keys_are_uniformly_bounded_path_safe_printable_ascii() -> None:
    """Step keys are bounded and path-safe.

    Every key is printable ASCII without separators or whitespace.
    """
    config = gwas_config(
        sample_set={"s": "/data/s.samples"},
        phenotypes=["height"],
        target_chromosomes=["../etc/passwd", "chr 1", "\u2169", "x"],
    )
    steps = gwas_plan(config, GwasBatching(chroms_per_batch=2))

    for step_key in steps.step_keys:
        assert len(step_key) <= 256
        assert step_key not in (".", "..")
        assert "/" not in step_key
        assert "\\" not in step_key
        assert all(
            not character.isspace() and 0x21 <= ord(character) <= 0x7E
            for character in step_key
        )


def test_overlong_chromosome_values_are_rejected_rather_than_truncated() -> None:
    """Unbounded member values are rejected: overlong chromosome values are rejected, not truncated."""
    config = gwas_config(
        sample_set={"s": "/data/s.samples"},
        phenotypes=["height"],
        target_chromosomes=["x" * 200],
    )
    with pytest.raises(InvalidConfigurationError, match="overlong"):
        gwas_plan(config, GwasBatching())


def test_unicode_chromosome_values_stay_verbatim_in_derived_configs() -> None:
    """The scientific config values stay untouched: unicode chromosome values stay verbatim."""
    config = gwas_config(
        sample_set={"s": "/data/s.samples"},
        phenotypes=["height"],
        target_chromosomes=["\u2169"],
    )
    steps = gwas_plan(config, GwasBatching())
    assert explicit(steps[0].target_chromosomes) == ["\u2169"]


# --- explicit selection validation --------------------------------------------


@pytest.mark.parametrize(
    ("axis", "empty"),
    [("sample_set", {}), ("phenotypes", []), ("target_chromosomes", None)],
)
def test_missing_axis_members_are_rejected(axis: str, empty: object) -> None:
    config = gwas_config(**{axis: empty})
    with pytest.raises(InvalidConfigurationError, match=axis):
        gwas_plan(config, GwasBatching())


def test_file_only_sample_set_config_does_not_substitute_for_members() -> None:
    """Implicit-selection rejection: a file-only ``sample_set_config`` does not substitute for members."""
    config = gwas_config(sample_set=None, sample_set_config="/data/sample-sets.yaml")
    with pytest.raises(InvalidConfigurationError, match="sample_set"):
        gwas_plan(config, GwasBatching())


def test_sample_set_config_alongside_explicit_members_is_ambiguous() -> None:
    """Ambiguous-selection rejection: ``sample_set_config`` alongside explicit members is ambiguous."""
    config = gwas_config(sample_set_config="/data/sample-sets.yaml")
    with pytest.raises(InvalidConfigurationError, match="sample_set_config"):
        gwas_plan(config, GwasBatching())


def test_file_only_phenotype_list_does_not_substitute_for_members() -> None:
    """Implicit-selection rejection: a file-only ``phenotype_list`` does not substitute for members."""
    config = gwas_config(phenotypes=None, phenotype_list="/data/traits.txt")
    with pytest.raises(InvalidConfigurationError, match="phenotypes"):
        gwas_plan(config, GwasBatching())


def test_phenotype_list_alongside_explicit_members_is_ambiguous() -> None:
    """Ambiguous-selection rejection: ``phenotype_list`` alongside explicit members is ambiguous."""
    config = gwas_config(phenotype_list="/data/traits.txt")
    with pytest.raises(InvalidConfigurationError, match="phenotype_list"):
        gwas_plan(config, GwasBatching())


def test_duplicate_phenotype_members_are_rejected_before_chunking() -> None:
    """Duplicate-member rejection: duplicate phenotype members are rejected before chunking."""
    config = gwas_config(phenotypes=["height", "bmi", "height"])
    with pytest.raises(InvalidConfigurationError, match="duplicate"):
        gwas_plan(
            config,
            GwasBatching(
                sample_sets_per_batch=1,
                phenotypes_per_batch=1,
                chroms_per_batch=1,
            ),
        )


def test_duplicate_chromosome_members_are_rejected_before_chunking() -> None:
    """Duplicate-member rejection: duplicate chromosome members are rejected before chunking."""
    config = gwas_config(target_chromosomes=["1", "1"])
    with pytest.raises(InvalidConfigurationError, match="duplicate"):
        gwas_plan(
            config,
            GwasBatching(
                sample_sets_per_batch=1,
                phenotypes_per_batch=1,
                chroms_per_batch=1,
            ),
        )


# --- call-first batching wrapper -------------------------------------------------


def batchable_gwas_spec(config: GwasConfig) -> Any:
    """One GWAS run spec over ``config`` from an isolated in-memory session.

    The spec is created through the session handle's ``config``
    constructor from the fixture config's own generated dictionary, so the
    spec's config is content-equal to the fixture while being an
    independently constructed generated instance: the generated
    ``GwasConfig`` randomizes its Rust ``HashMap`` presentation order per
    instance, which the split canonicalizes away, and parity below is
    compared through ``to_dict()`` projections rather than identity.

    The spec's own type is deliberately not annotated: it does not exist
    yet (the batchable spec class lands with the production work), and the
    tests must stay red on the missing ``.batched`` attribute rather than
    on a collection-time import error that would break the green suites
    sharing this module.
    """
    context = SessionContext(state_backend=InMemoryRunStateBackend())
    return context.tools.gwas(**config.to_dict())


def test_batched_spec_planned_steps_match_the_facade_split() -> None:
    """A batched spec plans exactly the batching facade's own split.

    The call-first wrapper must delegate to -- never re-implement -- the
    validated :meth:`GwasBatching.split` facade: ``planned_steps()`` on a
    spec carrying batching options equals the facade's own split of the
    same config, including the batcher's human-readable step keys and the
    ``{"strategy": "gwas", "options": ...}`` provenance record. Derived
    configs are compared through the generated ``to_dict()`` projection
    because the generated ``GwasConfig`` compares by identity, so
    ``Steps`` equality alone could not prove the configs match.
    """
    config = gwas_config()
    batching = GwasBatching(
        sample_sets_per_batch=1,
        phenotypes_per_batch=2,
        chroms_per_batch=1,
    )

    planned = (
        batchable_gwas_spec(config)
        .batched(
            sample_sets_per_batch=1,
            phenotypes_per_batch=2,
            chroms_per_batch=1,
        )
        .planned_steps()
    )
    expected = batching.split(config)

    assert planned.step_keys == expected.step_keys
    assert dict(planned.provenance) == dict(expected.provenance)
    assert [derived.to_dict() for derived in planned] == [
        reference.to_dict() for reference in expected
    ]


def test_repeated_batched_replaces_options_without_mutating_the_spec() -> None:
    """A second ``.batched`` call replaces every option; specs never mutate.

    Replacement is whole-value: fields omitted from the second call fall
    back to the batching model's own defaults, never to the first call's
    values. The earlier values are untouched as well: the unbatched spec
    keeps planning its single raw positional step, and the first batched
    spec keeps planning with its own options after the second call
    replaced them on a new value.
    """
    config = gwas_config()
    spec = batchable_gwas_spec(config)

    first = spec.batched(
        sample_sets_per_batch=2,
        phenotypes_per_batch=3,
        chroms_per_batch=2,
    )
    first_keys = first.planned_steps().step_keys

    second = first.batched(chroms_per_batch=1)

    # The unbatched spec still plans the single raw positional step...
    assert spec.planned_steps().step_keys == ("gwas-00000",)
    # ...and the first batched spec keeps its own options after the
    # second call.
    assert first.planned_steps().step_keys == first_keys
    # The second call replaced every option: its plan equals a fresh
    # facade split carrying only chroms_per_batch, with the model's
    # defaults for the omitted fields.
    second_plan = second.planned_steps()
    expected = GwasBatching(chroms_per_batch=1).split(config)
    assert second_plan.step_keys == expected.step_keys
    assert dict(second_plan.provenance) == dict(expected.provenance)


def test_fit_batch_to_instance_off_keeps_scalar_phenotype_chunks() -> None:
    config = gwas_config(phenotypes=["a", "b", "c", "d"], target_chromosomes=["1", "2"])
    steps = GwasBatching(
        sample_sets_per_batch=1,
        phenotypes_per_batch=2,
        chroms_per_batch=1,
    ).split(config)

    assert isinstance(GwasBatching().placement_strategy(), DefaultPoolStrategy)
    phenotype_chunks = [tuple(explicit(derived.phenotypes)) for derived in steps]
    assert phenotype_chunks == [
        ("a", "b"),
        ("a", "b"),
        ("c", "d"),
        ("c", "d"),
        ("a", "b"),
        ("a", "b"),
        ("c", "d"),
        ("c", "d"),
    ]


def test_fit_batch_to_instance_sizes_phenotype_chunks_at_plan_time() -> None:
    config = gwas_config(phenotypes=["a", "b", "c", "d"], target_chromosomes=["1", "2"])
    batching = GwasBatching(
        sample_sets_per_batch=2,
        phenotypes_per_batch=2,
        chroms_per_batch=2,
        fit_batch_to_instance=True,
    )
    steps = batching.split(config)

    assert isinstance(batching.placement_strategy(), GwasPhenotypeStrategy)
    assert len(steps) == 8
    covered: list[tuple[str, str, str]] = []
    for derived in steps:
        phenotype_chunk = explicit(derived.phenotypes)
        assert len(phenotype_chunk) == 2
        assert len(explicit(derived.target_chromosomes)) == 1
        assert len(explicit(derived.sample_set)) == 1
        for phenotype in phenotype_chunk:
            covered.append(
                (
                    next(iter(explicit(derived.sample_set))),
                    phenotype,
                    explicit(derived.target_chromosomes)[0],
                )
            )
    # Sorted equality proves complete, disjoint coverage.
    assert sorted(covered) == sorted(
        (sample_set, phenotype, chromosome)
        for sample_set in ("cohort_a", "cohort_b")
        for phenotype in ("a", "b", "c", "d")
        for chromosome in ("1", "2")
    )
    sample_sets = [next(iter(explicit(derived.sample_set))) for derived in steps]
    chroms = [explicit(derived.target_chromosomes)[0] for derived in steps]
    # Chromosome-major order; phenotype chunks interleave per sample set.
    assert sample_sets == ["cohort_a", "cohort_a", "cohort_b", "cohort_b"] * 2
    assert chroms == ["1"] * 4 + ["2"] * 4


def test_fit_batch_to_instance_sizes_the_phenotype_chunk_per_chromosome() -> None:
    config = gwas_config(
        phenotypes=["a", "b", "c", "d"], target_chromosomes=["1", "22"]
    )
    batching = GwasBatching(fit_batch_to_instance=True)

    steps = batching.split(config)

    # 2 sample sets x (2 chr1 chunks + 1 chr22 chunk); a shared
    # conservative chunk would have made 8 steps.
    assert len(steps) == 6
    assert [explicit(step.target_chromosomes)[0] for step in steps] == [
        "1",
        "1",
        "1",
        "1",
        "22",
        "22",
    ]
    assert [tuple(explicit(step.phenotypes)) for step in steps] == [
        ("a", "b"),
        ("c", "d"),
        ("a", "b"),
        ("c", "d"),
        ("a", "b", "c", "d"),
        ("a", "b", "c", "d"),
    ]
    covered: list[tuple[str, str, str]] = []
    for derived in steps:
        for phenotype in explicit(derived.phenotypes):
            covered.append(
                (
                    next(iter(explicit(derived.sample_set))),
                    phenotype,
                    explicit(derived.target_chromosomes)[0],
                )
            )
    assert sorted(covered) == sorted(
        (sample_set, phenotype, chromosome)
        for sample_set in ("cohort_a", "cohort_b")
        for phenotype in ("a", "b", "c", "d")
        for chromosome in ("1", "22")
    )


def test_fit_batch_to_instance_sizing_settings_still_shape_the_chunk() -> None:
    config = gwas_config(phenotypes=["a", "b", "c", "d"], target_chromosomes=["1"])

    per_core = GwasBatching(fit_batch_to_instance=True, phenotypes_per_core=2).split(
        config
    )
    minimum = GwasBatching(
        fit_batch_to_instance=True, min_phenotype_batch_size=4
    ).split(config)
    modifier = GwasBatching(
        fit_batch_to_instance=True, chromosome_modifiers={"1": 1.0}
    ).split(config)

    assert [tuple(explicit(step.phenotypes)) for step in per_core] == [
        ("a", "b", "c"),
        ("d",),
    ] * 2
    assert [tuple(explicit(step.phenotypes)) for step in minimum] == [
        ("a", "b", "c", "d")
    ] * 2
    assert [tuple(explicit(step.phenotypes)) for step in modifier] == [
        ("a", "b", "c", "d")
    ] * 2


def test_fit_batch_to_instance_rejects_unknown_chromosomes_at_plan_time() -> None:
    config = gwas_config(target_chromosomes=["chrM"])
    with pytest.raises(InvalidConfigurationError, match="chrM"):
        GwasBatching(fit_batch_to_instance=True).split(config)


def test_fit_batch_to_instance_rejects_unsatisfiable_minimum_at_plan_time() -> None:
    config = gwas_config()
    with pytest.raises(InvalidConfigurationError) as excinfo:
        GwasBatching(fit_batch_to_instance=True, min_phenotype_batch_size=16).split(
            config
        )
    message = str(excinfo.value)
    assert "min_fallback_vcpus" in message
    assert (
        "min_phenotype_batch_size <= phenotypes_per_core * min_fallback_vcpus"
        in message
    )
    assert "16 <= 1 * 8" in message
    assert "raise min_fallback_vcpus" in message


def test_fit_batch_to_instance_rejects_duplicate_chromosome_members_before_chunking() -> (
    None
):
    """Grouped splits see one chromosome each; validate duplicates before grouping."""
    config = gwas_config(target_chromosomes=["1", "1"])
    batcher = _ChromPhenotypeBatcher(GwasBatching(fit_batch_to_instance=True))
    with pytest.raises(
        InvalidConfigurationError, match="declares duplicate members"
    ) as excinfo:
        batcher.split(tool="gwas", config=config)
    assert "target_chromosomes" in str(excinfo.value)


def test_fit_batch_to_instance_rejects_min_fallback_vcpus_above_the_largest_c4_tier() -> (
    None
):
    """Fail before persistence: no walk member could ever carry such chunks."""
    config = gwas_config(target_chromosomes=["22"])
    with pytest.raises(InvalidConfigurationError) as excinfo:
        GwasBatching(fit_batch_to_instance=True, min_fallback_vcpus=384).split(config)
    message = str(excinfo.value)
    assert "min_fallback_vcpus" in message
    assert "384" in message
    assert "288" in message
    assert "lower min_fallback_vcpus" in message

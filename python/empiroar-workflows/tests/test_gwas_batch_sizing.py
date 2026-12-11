"""Pure tests for GWAS phenotype-batch sizing and the C4 core walk.

Sizing is a function of machine type, chromosome, and batching options.
These tests do not submit Batch jobs and do not sleep.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import pytest
from empiroar.core import GwasConfig
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.invokers.gcp.instance_selector import ResolvedInstance
from empiroar.workflows.invokers.gcp.placement import (
    DefaultPoolStrategy,
    log_landed,
)
from empiroar.workflows.model import ToolCommand
from empiroar.workflows.tools.gwas.gwas import GwasBatching
from empiroar.workflows.tools.gwas.sizing import (
    GRCH38_CHROMOSOME_MODIFIERS,
    GwasPhenotypeStrategy,
    c4_core_walk,
    chromosome_modifier,
    phenotype_batch_size_for_machine,
    vcpus_for_machine,
)

_PUBLISHED_AUTOSOME_MODIFIERS = {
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
}

_DEFAULT_FLOOR = 8
_WALK_VCPUS_FROM_32 = (32, 24, 16, 8, 48, 96, 144, 192, 288)


def _instance(machine_type: str) -> ResolvedInstance:
    return ResolvedInstance(
        machine_type=machine_type, disk_type="pd-balanced", weight=1
    )


def _gwas_command(
    *,
    phenotypes: str = "p1,p2,p3,p4,p5,p6,p7,p8,p9,p10",
    threads: str = "16",
    chromosome: str = "22",
    extra: tuple[str, ...] = (),
) -> ToolCommand:
    argv = (
        "empiroar",
        "gwas",
        "--phenotypes",
        phenotypes,
        "--threads",
        threads,
        "--target-chromosomes",
        chromosome,
        *extra,
    )
    return ToolCommand(step_key="gwas-00000", argv=argv, env={})


def _strategy(**overrides: object) -> GwasPhenotypeStrategy:
    settings: dict[str, object] = {
        "phenotypes_per_core": 1,
        "min_phenotype_batch_size": 1,
        "chromosome_modifiers": None,
        "min_fallback_vcpus": _DEFAULT_FLOOR,
    }
    settings.update(overrides)
    return GwasPhenotypeStrategy(**settings)  # type: ignore[arg-type]


def _member(variant: str, vcpus: int, lssd: bool) -> str:
    suffix = "-lssd" if lssd else ""
    return f"c4-{variant}-{vcpus}{suffix}"


def _gwas_config(**overrides: Any) -> GwasConfig:
    settings: dict[str, Any] = {
        "genetic_data": "/data/genetic.roar",
        "phenotype_data": "/data/phenotypes.parquet",
        "output": "/data/out/gwas",
        "phenotypes": [f"p{index}" for index in range(1, 21)],
        "sample_set": {"alpha": "/data/alpha.samples"},
        "target_chromosomes": ["22"],
        "write_mode": "error-if-exists",
    }
    settings.update(overrides)
    return GwasConfig(
        settings.pop("genetic_data"),
        settings.pop("phenotype_data"),
        settings.pop("output"),
        **settings,
    )


def _command_from_config(config: GwasConfig) -> ToolCommand:
    return ToolCommand(
        step_key="gwas-00000",
        argv=("empiroar", *config.to_cli_tokens()),
        env={},
    )


def _threads_value(argv: tuple[str, ...]) -> str:
    return argv[argv.index("--threads") + 1]


def _threads_precede_gwas(argv: tuple[str, ...], threads: str) -> None:
    gwas_at = argv.index("gwas")
    assert argv[gwas_at - 2 : gwas_at] == ("--threads", threads)


class TestVcpusForMachine:
    def test_trailing_vcpus_and_lssd_suffix(self) -> None:
        assert vcpus_for_machine("c4-highcpu-32") == 32
        assert vcpus_for_machine("c4-standard-48-lssd") == 48

    def test_rejects_unparsable_type(self) -> None:
        with pytest.raises(ValueError, match="not-a-machine"):
            vcpus_for_machine("not-a-machine")


class TestC4CoreWalk:
    @pytest.mark.parametrize(
        ("variant", "lssd"),
        [
            ("standard", False),
            ("highcpu", False),
            ("highmem", False),
            ("standard", True),
            ("highmem", True),
        ],
    )
    def test_walk_from_32_at_default_floor(self, variant: str, lssd: bool) -> None:
        drawn = _member(variant, 32, lssd)
        walked = c4_core_walk(drawn, _DEFAULT_FLOOR)
        assert [vcpus_for_machine(machine) for machine in walked] == list(
            _WALK_VCPUS_FROM_32
        )
        for machine in walked:
            if lssd:
                assert machine.endswith("-lssd")
            else:
                assert not machine.endswith("-lssd")
            assert machine.startswith(f"c4-{variant}-")

    def test_highcpu_has_no_lssd_members(self) -> None:
        walked = c4_core_walk("c4-highcpu-32", _DEFAULT_FLOOR)
        assert not any(machine.endswith("-lssd") for machine in walked)

    def test_lssd_stays_on_lssd(self) -> None:
        walked = c4_core_walk("c4-standard-32-lssd", _DEFAULT_FLOOR)
        assert walked[0] == "c4-standard-32-lssd"
        assert all(machine.endswith("-lssd") for machine in walked)
        assert all("highcpu" not in machine for machine in walked)

    def test_floor_equal_to_drawn_yields_drawn_plus_larger_only(self) -> None:
        walked = c4_core_walk("c4-highcpu-32", 32)
        counts = [vcpus_for_machine(machine) for machine in walked]
        assert counts[0] == 32
        assert all(count >= 32 for count in counts)
        assert 24 not in counts
        assert counts == [32, 48, 96, 144, 192, 288]

    def test_drawn_below_floor_is_kept_and_smaller_counts_are_not(self) -> None:
        walked = c4_core_walk("c4-highcpu-4", _DEFAULT_FLOOR)
        counts = [vcpus_for_machine(machine) for machine in walked]
        assert counts[0] == 4
        assert 2 not in counts
        assert all(count == 4 or count >= _DEFAULT_FLOOR for count in counts)

    def test_non_c4_drawn_type_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="n2-standard-4"):
            c4_core_walk("n2-standard-4", _DEFAULT_FLOOR)


class TestChromosomeModifiers:
    def test_published_table_including_explicit_sex_chromosomes(self) -> None:
        assert dict(GRCH38_CHROMOSOME_MODIFIERS) == {
            **_PUBLISHED_AUTOSOME_MODIFIERS,
            "chrX": 2.0,
            "chrY": 0.5,
        }
        assert chromosome_modifier("chr1", None) == 4.90
        assert chromosome_modifier("chr2", None) == 4.77
        assert chromosome_modifier("chr11", None) == 2.66
        assert chromosome_modifier("chr21", None) == 0.92
        assert chromosome_modifier("chr22", None) == 1.00

    def test_bare_and_prefixed_keys_override_the_same_entry(self) -> None:
        assert chromosome_modifier("1", {"chr1": 3.2}) == 3.2
        assert chromosome_modifier("chr1", {"1": 3.2}) == 3.2
        assert chromosome_modifier("chr2", {"chr1": 3.2}) == 4.77

    def test_unknown_chromosome_names_itself(self) -> None:
        with pytest.raises(ValueError, match="chrM"):
            chromosome_modifier("chrM", None)
        with pytest.raises(ValueError, match="chrUn_GL000220v1"):
            chromosome_modifier("chrUn_GL000220v1", None)

    def test_modifier_at_or_below_zero_raises(self) -> None:
        with pytest.raises(ValueError, match="chr22"):
            chromosome_modifier("chr22", {"chr22": 0})
        with pytest.raises(ValueError, match="chr22"):
            chromosome_modifier("chr22", {"chr22": -1.0})


class TestPhenotypeBatchSize:
    def test_chr22_on_32_cores_is_one_phenotype_per_core(self) -> None:
        assert phenotype_batch_size_for_machine(32, 1, 1.00, 1) == 32

    def test_length_derived_chr1_is_7_and_override_3_2_is_10(self) -> None:
        default = chromosome_modifier("chr1", None)
        override = chromosome_modifier("chr1", {"chr1": 3.2})
        assert default == 4.90
        assert phenotype_batch_size_for_machine(32, 1, default, 1) == 7
        assert phenotype_batch_size_for_machine(32, 1, override, 1) == 10

    def test_clamps_to_min_batch_size_and_to_phenotypes_per_core_times_vcpus(
        self,
    ) -> None:
        assert phenotype_batch_size_for_machine(4, 1, 100.0, 2) == 2
        assert phenotype_batch_size_for_machine(8, 1, 0.1, 1) == 8

    def test_half_up_point_five_is_not_bankers_rounding(self) -> None:
        assert phenotype_batch_size_for_machine(1, 1, 2.0, 1) == 1


class TestGwasPhenotypeStrategy:
    def test_uses_the_first_ranked_machine_and_walks_c4_siblings_only(self) -> None:
        command = _gwas_command(chromosome="22", phenotypes="a,b,c,d")
        ranked = (
            _instance("c4-highcpu-32"),
            _instance("n2-standard-4"),
            _instance("c4-highcpu-8"),
        )
        records = _strategy().candidates(command, ranked)
        machines = tuple(record.instance.machine_type for record in records)
        assert machines[0] == "c4-highcpu-32"
        assert "n2-standard-4" not in machines
        assert machines == c4_core_walk("c4-highcpu-32", _DEFAULT_FLOOR)
        assert all(record.instance.disk_type == "pd-balanced" for record in records)

    def test_non_c4_draw_is_a_configuration_error(self) -> None:
        with pytest.raises(InvalidConfigurationError, match="n2-standard-4"):
            _strategy().candidates(
                _gwas_command(),
                (_instance("n2-standard-4"), _instance("c4-highcpu-16")),
            )

    def test_carries_the_full_planned_phenotype_list_on_every_candidate(self) -> None:
        phenotypes = tuple(f"p{index}" for index in range(1, 21))
        command = _gwas_command(
            phenotypes=",".join(phenotypes),
            threads="32",
            chromosome="22",
            extra=("gc_batch/machine_type=c4-highcpu-32", "--keep-me", "yes"),
        )
        records = _strategy().candidates(command, (_instance("c4-highcpu-32"),))
        first = records[0]
        argv = first.command.argv
        assert argv[argv.index("--phenotypes") + 1] == ",".join(phenotypes)
        assert argv[argv.index("--threads") + 1] == "32"
        assert argv[argv.index("--keep-me") + 1] == "yes"
        assert "gc_batch/machine_type=c4-highcpu-32" in argv
        assert first.metadata == {}
        smaller = next(
            record
            for record in records
            if record.instance.machine_type == "c4-highcpu-24"
        )
        smaller_argv = smaller.command.argv
        assert smaller_argv[smaller_argv.index("--phenotypes") + 1] == ",".join(
            phenotypes
        )
        assert smaller_argv[smaller_argv.index("--threads") + 1] == "24"
        assert "gc_batch/machine_type=c4-highcpu-24" in smaller_argv
        assert all(record.metadata == {} for record in records)

    def test_skips_siblings_that_cannot_fit_the_planned_list(self) -> None:
        phenotypes = ",".join(f"p{index}" for index in range(1, 21))
        command = _gwas_command(phenotypes=phenotypes, chromosome="22")
        records = _strategy().candidates(command, (_instance("c4-highcpu-32"),))
        machines = tuple(record.instance.machine_type for record in records)
        # chr22 capacity == vCPUs; only siblings with 20+ vCPUs fit the list.
        assert machines == (
            "c4-highcpu-32",
            "c4-highcpu-24",
            "c4-highcpu-48",
            "c4-highcpu-96",
            "c4-highcpu-144",
            "c4-highcpu-192",
            "c4-highcpu-288",
        )
        for record in records:
            argv = record.command.argv
            assert argv[argv.index("--phenotypes") + 1] == phenotypes

    def test_below_floor_draw_is_skipped_and_walk_continues_at_floor_tier(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        phenotypes = ",".join(f"p{index}" for index in range(1, 9))
        command = _gwas_command(phenotypes=phenotypes, chromosome="22")
        records = _strategy().candidates(command, (_instance("c4-highcpu-4"),))
        machines = tuple(record.instance.machine_type for record in records)
        # The 4-vCPU draw has capacity 4 < 8 and is skipped; floor-tier siblings fit.
        assert machines == (
            "c4-highcpu-8",
            "c4-highcpu-16",
            "c4-highcpu-24",
            "c4-highcpu-32",
            "c4-highcpu-48",
            "c4-highcpu-96",
            "c4-highcpu-144",
            "c4-highcpu-192",
            "c4-highcpu-288",
        )
        for record in records:
            argv = record.command.argv
            assert argv[argv.index("--phenotypes") + 1] == phenotypes
        assert any("c4-highcpu-4" in record.getMessage() for record in caplog.records)

    def test_no_walk_machine_can_carry_the_complete_list_fails_loudly(
        self,
    ) -> None:
        """The skip-and-continue walk needs a terminal failure, not silent drops."""
        phenotypes = ",".join(f"p{index}" for index in range(400))
        command = _gwas_command(phenotypes=phenotypes, chromosome="22")
        with pytest.raises(
            InvalidConfigurationError, match="complete planned phenotype list of 400"
        ) as excinfo:
            _strategy().candidates(command, (_instance("c4-highcpu-32"),))
        message = str(excinfo.value)
        # Names the largest capacity tried (the 288-vCPU sibling) and the fix.
        assert "288" in message
        assert "walk member" in message
        assert "lower min_fallback_vcpus" in message
        assert "re-plan" in message

    def test_rewrites_machine_type_inside_a_comma_joined_tags_value(self) -> None:
        command = _gwas_command(
            phenotypes="p1,p2",
            extra=("--tags", "team=etx,gc_batch/machine_type=c4-highcpu-32,run=1"),
        )
        records = _strategy().candidates(command, (_instance("c4-highcpu-32"),))
        smaller = next(
            record
            for record in records
            if record.instance.machine_type == "c4-highcpu-8"
        )
        argv = smaller.command.argv
        assert argv[argv.index("--tags") + 1] == (
            "team=etx,gc_batch/machine_type=c4-highcpu-8,run=1"
        )

    def test_clamps_threads_to_vcpus_and_carries_no_metadata(self) -> None:
        command = _gwas_command(phenotypes="only", threads="16", chromosome="22")
        records = _strategy().candidates(command, (_instance("c4-highcpu-32"),))
        argv = records[0].command.argv
        assert argv[argv.index("--phenotypes") + 1] == "only"
        assert argv[argv.index("--threads") + 1] == "16"
        assert records[0].metadata == {}

    def test_modifier_override_gates_capacity_not_a_sized_prefix(self) -> None:
        phenotypes = ",".join(f"t{index}" for index in range(10))
        command = _gwas_command(phenotypes=phenotypes, threads="32", chromosome="chr1")
        # The default 4.90 chr1 modifier sizes the 32-vCPU draw to 7 < 10,
        # so the draw is skipped and 48 vCPUs fits first; the 3.2 override
        # reaches 10 at the draw, restoring it to the head of the walk.
        default_records = _strategy().candidates(command, (_instance("c4-highcpu-32"),))
        default_machines = tuple(
            record.instance.machine_type for record in default_records
        )
        assert default_machines == (
            "c4-highcpu-48",
            "c4-highcpu-96",
            "c4-highcpu-144",
            "c4-highcpu-192",
            "c4-highcpu-288",
        )
        override_records = _strategy(chromosome_modifiers={"1": 3.2}).candidates(
            command, (_instance("c4-highcpu-32"),)
        )
        override_machines = tuple(
            record.instance.machine_type for record in override_records
        )
        assert override_machines[0] == "c4-highcpu-32"
        for record in (*default_records, *override_records):
            argv = record.command.argv
            assert argv[argv.index("--phenotypes") + 1] == phenotypes

    def test_empty_ranked_order_is_a_configuration_error(self) -> None:
        with pytest.raises(InvalidConfigurationError, match="ranked"):
            _strategy().candidates(_gwas_command(), ())

    def test_missing_threads_inserts_vcpus_before_gwas_subcommand(self) -> None:
        command = _command_from_config(_gwas_config())
        assert "--threads" not in command.argv
        records = _strategy().candidates(command, (_instance("c4-highcpu-32"),))
        _threads_precede_gwas(records[0].command.argv, "32")
        smaller = next(
            record
            for record in records
            if record.instance.machine_type == "c4-highcpu-24"
        )
        _threads_precede_gwas(smaller.command.argv, "24")

    def test_explicit_threads_clamp_to_sibling_vcpus(self) -> None:
        high = _command_from_config(_gwas_config(threads=48))
        low = _command_from_config(_gwas_config(threads=4))
        high_records = _strategy().candidates(high, (_instance("c4-highcpu-32"),))
        assert _threads_value(high_records[0].command.argv) == "32"
        high_twenty_four = next(
            record
            for record in high_records
            if record.instance.machine_type == "c4-highcpu-24"
        )
        assert _threads_value(high_twenty_four.command.argv) == "24"
        low_records = _strategy().candidates(low, (_instance("c4-highcpu-32"),))
        assert _threads_value(low_records[0].command.argv) == "4"
        low_twenty_four = next(
            record
            for record in low_records
            if record.instance.machine_type == "c4-highcpu-24"
        )
        assert _threads_value(low_twenty_four.command.argv) == "4"

    def test_skips_siblings_that_cannot_satisfy_min_phenotype_batch_size(self) -> None:
        records = _strategy(
            min_phenotype_batch_size=16, min_fallback_vcpus=8
        ).candidates(_gwas_command(), (_instance("c4-highcpu-32"),))
        machines = tuple(record.instance.machine_type for record in records)
        assert machines[0] == "c4-highcpu-32"
        assert "c4-highcpu-8" not in machines
        assert "c4-highcpu-16" in machines

    def test_draw_that_cannot_satisfy_min_phenotype_batch_size_is_skipped(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        records = _strategy(min_phenotype_batch_size=16).candidates(
            _gwas_command(), (_instance("c4-highcpu-8"),)
        )
        machines = tuple(record.instance.machine_type for record in records)
        assert machines[0] == "c4-highcpu-16"
        assert "c4-highcpu-8" not in machines
        assert any("c4-highcpu-8" in record.getMessage() for record in caplog.records)

    def test_landed_log_renders_metadata_as_opaque_key_value(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        log_landed(
            run_id="0123456789abcdef0123456789abcdef",
            step_key="gwas-00000",
            attempt=1,
            total=1,
            machine_type="c4-highcpu-16",
            job_name="jobs/one",
            metadata={"opaque_key": "value-a,value-b"},
        )
        assert "opaque_key=value-a,value-b" in caplog.text
        events = [
            record.__dict__.get("event")
            for record in caplog.records
            if record.__dict__.get("event") == "placement_landed"
        ]
        assert events == ["placement_landed"]


class TestGwasBatchingPlacementStrategy:
    def test_policy_off_returns_default_pool_strategy(self) -> None:
        strategy = GwasBatching().placement_strategy()
        assert isinstance(strategy, DefaultPoolStrategy)

    def test_policy_on_returns_gwas_phenotype_strategy(self) -> None:
        strategy = GwasBatching(fit_batch_to_instance=True).placement_strategy()
        assert isinstance(strategy, GwasPhenotypeStrategy)

    def test_placement_strategy_forwards_non_default_options_and_round_trips(
        self,
    ) -> None:
        phenotypes = tuple(f"p{index}" for index in range(1, 21))
        command = _gwas_command(
            phenotypes=",".join(phenotypes),
            threads="32",
            chromosome="1",
        )
        batching = GwasBatching(
            fit_batch_to_instance=True,
            phenotypes_per_core=2,
            min_phenotype_batch_size=16,
            chromosome_modifiers={"1": 3.2},
            min_fallback_vcpus=16,
        )
        ranked = (_instance("c4-highcpu-32"),)

        def _assert_candidates(strategy: GwasPhenotypeStrategy) -> None:
            records = strategy.candidates(command, ranked)
            machines = tuple(record.instance.machine_type for record in records)
            assert machines[0] == "c4-highcpu-32"
            # min_fallback_vcpus=16 drops the 8-core sibling; the 16/24-core
            # siblings cannot carry 20 phenotypes (their capacity is 16).
            assert "c4-highcpu-8" not in machines
            assert "c4-highcpu-16" not in machines
            assert "c4-highcpu-24" not in machines
            assert "c4-highcpu-48" in machines
            argv = records[0].command.argv
            # The complete planned list runs on every candidate.
            assert argv[argv.index("--phenotypes") + 1] == ",".join(phenotypes)

        direct = batching.placement_strategy()
        assert isinstance(direct, GwasPhenotypeStrategy)
        _assert_candidates(direct)

        restored = GwasBatching(**batching.model_dump()).placement_strategy()
        assert isinstance(restored, GwasPhenotypeStrategy)
        _assert_candidates(restored)


class TestFitBatchToInstancePlanToPlacement:
    """``split()`` steps place with ``--phenotypes`` verbatim at every draw tier."""

    _CASES = [
        pytest.param("chr1", 1, None, id="chr1_default"),
        pytest.param("chr21", 1, None, id="chr21_default"),
        pytest.param("chrX", 1, None, id="chrX_default"),
        pytest.param("chr1", 2, None, id="chr1_two_per_core"),
        pytest.param("chr21", 2, None, id="chr21_two_per_core"),
        pytest.param("chr1", 1, {"1": 3.2}, id="chr1_override_3_2"),
    ]
    _DRAWS = [
        pytest.param("c4-highcpu-4", id="below_floor"),
        pytest.param("c4-highcpu-8", id="at_floor"),
        pytest.param("c4-highcpu-16", id="above_floor"),
    ]

    @pytest.mark.parametrize(("chromosome", "phenotypes_per_core", "overrides"), _CASES)
    @pytest.mark.parametrize("draw", _DRAWS)
    def test_split_steps_place_from_every_draw_tier_with_the_full_list(
        self,
        chromosome: str,
        phenotypes_per_core: int,
        overrides: Mapping[str, float] | None,
        draw: str,
    ) -> None:
        batching = GwasBatching(
            fit_batch_to_instance=True,
            phenotypes_per_core=phenotypes_per_core,
            chromosome_modifiers=overrides,
        )
        config = _gwas_config(
            phenotypes=[f"p{index}" for index in range(1, 16)],
            target_chromosomes=[chromosome],
        )
        steps = batching.split(config)
        assert steps, "the plan must emit at least one step"
        strategy = batching.placement_strategy()
        assert isinstance(strategy, GwasPhenotypeStrategy)
        ranked = (_instance(draw), _instance("n2-standard-8"))
        modifier = chromosome_modifier(chromosome, overrides)
        draw_capacity = phenotype_batch_size_for_machine(
            vcpus_for_machine(draw),
            phenotypes_per_core,
            modifier,
            batching.min_phenotype_batch_size,
        )

        covered: list[tuple[str, str]] = []
        for step in steps:
            planned = list(step.phenotypes)
            records = strategy.candidates(_command_from_config(step), ranked)
            assert records, "the walk must emit at least one fitting machine"
            machines = tuple(record.instance.machine_type for record in records)
            assert "n2-standard-8" not in machines
            if len(planned) <= draw_capacity:
                # The draw fits (always at/above floor, or a trailing short chunk).
                assert machines[0] == draw
            else:
                assert machines[0] != draw
                assert all(
                    vcpus_for_machine(machine) >= batching.min_fallback_vcpus
                    for machine in machines
                )
            for record in records:
                argv = record.command.argv
                assert argv[argv.index("--phenotypes") + 1] == ",".join(planned)
            covered.extend((phenotype, chromosome) for phenotype in planned)
        # Complete, disjoint coverage across every step and parametrization.
        assert sorted(covered) == sorted(
            (f"p{index}", chromosome) for index in range(1, 16)
        )


class TestGwasPhenotypeStrategyFailClosedArgv:
    """Planned argv must carry the flags the strategy rewrites."""

    def test_missing_phenotypes_flag_is_a_configuration_error(self) -> None:
        command = ToolCommand(
            step_key="gwas-00000",
            argv=(
                "empiroar",
                "gwas",
                "--threads",
                "16",
                "--target-chromosomes",
                "22",
            ),
            env={},
        )
        with pytest.raises(InvalidConfigurationError, match="--phenotypes"):
            _strategy().candidates(command, (_instance("c4-highcpu-32"),))

    def test_missing_target_chromosomes_flag_is_a_configuration_error(self) -> None:
        command = ToolCommand(
            step_key="gwas-00000",
            argv=(
                "empiroar",
                "gwas",
                "--phenotypes",
                "a,b",
                "--threads",
                "16",
            ),
            env={},
        )
        with pytest.raises(InvalidConfigurationError, match="--target-chromosomes"):
            _strategy().candidates(command, (_instance("c4-highcpu-32"),))

    def test_missing_gwas_subcommand_blocks_threads_insert(self) -> None:
        command = ToolCommand(
            step_key="gwas-00000",
            argv=(
                "empiroar",
                "--phenotypes",
                "a,b",
                "--target-chromosomes",
                "22",
            ),
            env={},
        )
        with pytest.raises(InvalidConfigurationError, match="gwas subcommand"):
            _strategy().candidates(command, (_instance("c4-highcpu-32"),))

    def test_non_integer_threads_is_a_configuration_error(self) -> None:
        command = _gwas_command(threads="eight")
        with pytest.raises(
            InvalidConfigurationError, match="--threads must be an integer"
        ):
            _strategy().candidates(command, (_instance("c4-highcpu-32"),))


class TestReviewGuards:
    """Closed-form guards for millibase floor, empty tokens, and frozen table."""

    def test_sub_millibase_override_raises_from_chromosome_modifier(self) -> None:
        with pytest.raises(ValueError, match="millibase"):
            chromosome_modifier("chr22", {"chr22": 0.0004})

    def test_sub_millibase_override_fails_closed_from_candidates(self) -> None:
        with pytest.raises(InvalidConfigurationError, match="millibase"):
            _strategy(chromosome_modifiers={"chr22": 0.0004}).candidates(
                _gwas_command(chromosome="22"),
                (_instance("c4-highcpu-32"),),
            )

    def test_published_chry_half_still_sizes(self) -> None:
        modifier = chromosome_modifier("chrY", None)
        assert modifier == 0.5
        # 0.5 millibases to 500; raw size is 64, then clamped to vcpus * ppc.
        assert phenotype_batch_size_for_machine(32, 1, modifier, 1) == 32

    def test_empty_phenotype_tokens_raise(self) -> None:
        ranked = (_instance("c4-highcpu-32"),)
        with pytest.raises(InvalidConfigurationError, match="phenotypes"):
            _strategy().candidates(_gwas_command(phenotypes=","), ranked)
        with pytest.raises(InvalidConfigurationError, match="phenotypes"):
            _strategy().candidates(_gwas_command(phenotypes="a,,b"), ranked)

    def test_comma_separated_phenotypes_are_carried_verbatim(self) -> None:
        records = _strategy().candidates(
            _gwas_command(phenotypes="a,b", chromosome="22"),
            (_instance("c4-highcpu-32"),),
        )
        argv = records[0].command.argv
        assert argv[argv.index("--phenotypes") + 1] == "a,b"

    def test_published_modifier_table_is_immutable(self) -> None:
        with pytest.raises(TypeError):
            GRCH38_CHROMOSOME_MODIFIERS["chr22"] = 9.9  # type: ignore[index]

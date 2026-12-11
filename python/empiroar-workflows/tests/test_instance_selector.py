"""Unit tests for WeightedRanker, SpotObtainabilityRanker, and InstanceChoice."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.invokers.gcp.instance_selector import (
    InstanceChoice,
    OrderedRanker,
    ResolvedInstance,
    SpotObtainabilityRanker,
    WeightedRanker,
    _ADVICE_SELECTION_KEY,
    capacity_advice_request_fields,
)


def _configured() -> ResolvedInstance:
    return ResolvedInstance(
        machine_type="c4-highcpu-16", disk_type="pd-balanced", weight=1
    )


def _choice(
    machine_type: str, *, weight: int = 1, disk_type: str | None = None
) -> InstanceChoice:
    return InstanceChoice(machine_type=machine_type, disk_type=disk_type, weight=weight)


class TestInstanceChoice:
    def test_weight_below_one_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="weight"):
            InstanceChoice(machine_type="n2-standard-8", weight=0)

    def test_empty_machine_type_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="machine_type"):
            InstanceChoice(machine_type="")

    def test_disk_type_defaults_to_none(self) -> None:
        choice = InstanceChoice(machine_type="n2-standard-8")
        assert choice.disk_type is None
        assert choice.weight == 1

    def test_instance_selector_module_does_not_import_compute(self) -> None:
        source = (
            Path(__file__).resolve().parents[1]
            / "empiroar"
            / "workflows"
            / "invokers"
            / "gcp"
            / "instance_selector.py"
        ).read_text(encoding="utf-8")
        assert "google.cloud.compute" not in source


class TestOrderedRanker:
    def test_pool_order_is_preserved(self) -> None:
        ranked = OrderedRanker(configured=_configured()).rank(
            (_choice("n2-standard-8", weight=1), _choice("c4-highcpu-8", weight=9))
        )
        assert [item.machine_type for item in ranked] == [
            "n2-standard-8",
            "c4-highcpu-8",
        ]

    def test_weights_never_reorder_the_pool(self) -> None:
        pool = tuple(_choice(f"n2-standard-{n}", weight=n) for n in (2, 4, 8, 16))
        for _ in range(20):
            ranked = OrderedRanker(configured=_configured()).rank(pool)
            assert [item.machine_type for item in ranked] == [
                choice.machine_type for choice in pool
            ]

    def test_missing_disk_comes_from_the_configured_machine(self) -> None:
        ranked = OrderedRanker(configured=_configured()).rank(
            (_choice("c4-highcpu-8"), _choice("c4-highcpu-4", disk_type="pd-ssd"))
        )
        assert [item.disk_type for item in ranked] == ["pd-balanced", "pd-ssd"]

    def test_empty_pool_returns_configured_machine(self) -> None:
        assert OrderedRanker(configured=_configured()).rank(()) == (_configured(),)

    def test_name_is_ordered(self) -> None:
        assert OrderedRanker(configured=_configured()).name == "ordered"


class TestWeightedRanker:
    def test_empty_pool_returns_configured_machine(self) -> None:
        ranker = WeightedRanker(configured=_configured(), rng=random.Random(0))
        ranked = ranker.rank(())
        assert ranked == (_configured(),)

    def test_single_item_is_that_item_without_choices(self) -> None:
        class BoomRandom(random.Random):
            def choices(self, *args: object, **kwargs: object) -> list[object]:
                raise AssertionError("single-item rank must not call random.choices")

        ranker = WeightedRanker(configured=_configured(), rng=BoomRandom(0))
        choice = _choice("n2-standard-4", weight=3, disk_type="pd-ssd")
        ranked = ranker.rank((choice,))
        assert len(ranked) == 1
        assert ranked[0].machine_type == "n2-standard-4"
        assert ranked[0].disk_type == "pd-ssd"
        assert ranked[0].weight == 3

    def test_single_item_fills_disk_from_configured(self) -> None:
        ranker = WeightedRanker(configured=_configured(), rng=random.Random(0))
        ranked = ranker.rank((_choice("n2-standard-2"),))
        assert ranked[0].disk_type == "pd-balanced"

    def test_weighted_draw_is_first_rest_keep_configured_order(self) -> None:
        pool = (
            _choice("a", weight=1),
            _choice("b", weight=1),
            _choice("c", weight=1),
        )
        rng = random.Random(0)
        drawn = rng.choices(range(3), weights=[1, 1, 1], k=1)[0]
        ranker = WeightedRanker(configured=_configured(), rng=random.Random(0))
        ranked = ranker.rank(pool)
        assert ranked[0].machine_type == pool[drawn].machine_type
        rest = [item.machine_type for item in ranked[1:]]
        expected_rest = [
            pool[index].machine_type for index in range(3) if index != drawn
        ]
        assert rest == expected_rest


class TestSpotObtainabilityRanker:
    def test_max_draws_uniformly_among_the_maximum_score(self) -> None:
        pool = (
            _choice("low", disk_type="pd-balanced"),
            _choice("high-a", disk_type="pd-balanced"),
            _choice("high-b", disk_type="pd-balanced"),
        )
        scores = {"low": 0.12, "high-a": 0.91, "high-b": 0.91}

        def obtainability(machine_types: Sequence[str]) -> Mapping[str, float]:
            assert tuple(machine_types) == ("low", "high-a", "high-b")
            return scores

        rng = random.Random(0)
        expected_first = pool[1 + rng.choice(range(2))].machine_type
        ranker = SpotObtainabilityRanker(
            obtainability=obtainability,
            algorithm="max",
            rng=random.Random(0),
        )
        ranked = ranker.rank(pool)
        assert ranked[0].machine_type == expected_first
        assert ranked[0].obtainability == 0.91
        rest = [item.machine_type for item in ranked[1:]]
        assert "low" in rest
        assert rest[-1] == "low"
        assert all(item.obtainability is not None for item in ranked)

    def test_spread_weights_by_obtainability(self) -> None:
        pool = (
            _choice("a", disk_type="pd-balanced"),
            _choice("b", disk_type="pd-balanced"),
            _choice("c", disk_type="pd-balanced"),
        )
        scores = {"a": 0.1, "b": 0.8, "c": 0.1}

        def obtainability(machine_types: Sequence[str]) -> Mapping[str, float]:
            return scores

        ranker = SpotObtainabilityRanker(
            obtainability=obtainability,
            algorithm="spread",
            rng=random.Random(1),
        )
        ranked = ranker.rank(pool)
        assert {item.machine_type for item in ranked} == {"a", "b", "c"}
        assert ranked[0].machine_type == "b"

    def test_zero_score_raises_before_any_job(self) -> None:
        pool = (
            _choice("a", disk_type="pd-balanced"),
            _choice("b", disk_type="pd-balanced"),
        )

        def obtainability(machine_types: Sequence[str]) -> Mapping[str, float]:
            return {"a": 0.0, "b": 0.0}

        ranker = SpotObtainabilityRanker(
            obtainability=obtainability, algorithm="max", rng=random.Random(0)
        )
        with pytest.raises(RuntimeError, match="zero obtainability score"):
            ranker.rank(pool)

    def test_advice_failure_propagates_without_weighted_fallback(self) -> None:
        pool = (
            _choice("a", disk_type="pd-balanced"),
            _choice("b", disk_type="pd-balanced"),
        )

        def obtainability(machine_types: Sequence[str]) -> Mapping[str, float]:
            raise OSError("quota")

        ranker = SpotObtainabilityRanker(
            obtainability=obtainability, algorithm="max", rng=random.Random(0)
        )
        with pytest.raises(RuntimeError, match="advice failed"):
            ranker.rank(pool)

    def test_zero_score_choice_is_dropped(self) -> None:
        pool = (
            _choice("dead", disk_type="pd-balanced"),
            _choice("live", disk_type="pd-balanced"),
        )

        def obtainability(machine_types: Sequence[str]) -> Mapping[str, float]:
            return {"dead": 0.0, "live": 0.4}

        ranker = SpotObtainabilityRanker(
            obtainability=obtainability, algorithm="max", rng=random.Random(0)
        )
        ranked = ranker.rank(pool)
        assert tuple(item.machine_type for item in ranked) == ("live",)

    def test_unknown_algorithm_is_rejected_at_construction(self) -> None:
        with pytest.raises(InvalidConfigurationError, match="max.*spread"):
            SpotObtainabilityRanker(
                obtainability=lambda _types: {},
                algorithm="median",  # type: ignore[arg-type]
            )


class TestCapacityAdviceRequestFields:
    def test_one_named_selection_lists_every_machine_type(self) -> None:
        machine_types = ("n2-standard-8", "n2-standard-4", "n2-standard-2")
        fields = capacity_advice_request_fields(machine_types, "SPOT")
        selections = fields["instance_selections"]
        assert isinstance(selections, Mapping)
        assert not isinstance(selections, list)
        assert len(selections) == 1
        name, selection = next(iter(selections.items()))
        assert name == _ADVICE_SELECTION_KEY
        assert isinstance(selection, Mapping)
        assert list(selection["machine_types"]) == list(machine_types)
        assert fields["size"] == 1
        assert fields["target_shape"] == "ANY_SINGLE_ZONE"
        assert fields["provisioning_model"] == "SPOT"

        try:
            from google.cloud import compute_v1
        except ImportError:
            return
        request = compute_v1.CapacityAdviceRequest(
            size=fields["size"],
            distribution_policy=compute_v1.CapacityAdviceRequestDistributionPolicy(
                target_shape=fields["target_shape"]
            ),
            instance_flexibility_policy=compute_v1.CapacityAdviceRequestInstanceFlexibilityPolicy(
                instance_selections={
                    key: compute_v1.CapacityAdviceRequestInstanceFlexibilityPolicyInstanceSelection(
                        machine_types=list(value["machine_types"]),
                    )
                    for key, value in selections.items()
                }
            ),
            instance_properties=compute_v1.CapacityAdviceRequestInstanceProperties(
                scheduling=compute_v1.CapacityAdviceRequestInstancePropertiesScheduling(
                    provisioning_model=fields["provisioning_model"]
                )
            ),
        )
        built = dict(request.instance_flexibility_policy.instance_selections)
        assert len(built) == 1
        assert list(next(iter(built.values())).machine_types) == list(machine_types)
        assert request.size == 1
        assert request.distribution_policy.target_shape == "ANY_SINGLE_ZONE"
        assert request.instance_properties.scheduling.provisioning_model == "SPOT"

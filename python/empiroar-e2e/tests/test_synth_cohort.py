"""Resolver tests for the synthetic cohort fixture cache.

The generator is injected. These tests never import msprime and never
download a fixture; the real ``generate_cohort_roar`` path is a bench-job
dependency, not a unit-test one.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import pytest
from importlib.metadata import PackageNotFoundError

from empiroar.e2e.shared.cohort import (
    SYNTH_BENCH_SHAPE,
    CohortGenerationError,
    CohortShape,
    _keep_site_count,
    resolve_cohort_roar,
)


def _shape(**overrides: Any) -> CohortShape:
    base = {
        "n_individuals": 8,
        "n_sites": 16,
        "chromosome": "chr1",
        "sequence_length": 1_000,
        "seed": 7,
    }
    base.update(overrides)
    return CohortShape(**base)


def _write_roar(shape: CohortShape, dest: Path) -> None:
    roar = dest / "dataset.roar"
    roar.mkdir()
    (roar / "placeholder").write_text("ok", encoding="utf-8")
    (dest / "cohort.trees").write_text("trees", encoding="utf-8")


def test_cache_key_changes_with_shape_and_version() -> None:
    shape = _shape()
    key = shape.cache_key("1.2.3")
    assert key == shape.cache_key("1.2.3")
    assert shape.cache_key("1.2.4") != key
    assert _shape(seed=8).cache_key("1.2.3") != key
    assert _shape(n_sites=17).cache_key("1.2.3") != key
    assert _shape(n_individuals=9).cache_key("1.2.3") != key
    assert _shape(chromosome="chr2").cache_key("1.2.3") != key
    assert _shape(sequence_length=2_000).cache_key("1.2.3") != key

    local = shape.cache_key("1.2.3+local")
    assert "/" not in local
    assert "\\" not in local
    assert "+" not in local
    assert Path(local).name == local


def test_miss_calls_generator_once_and_returns_roar(tmp_path: Path) -> None:
    calls: list[tuple[CohortShape, Path]] = []

    def generator(shape: CohortShape, dest: Path) -> None:
        calls.append((shape, dest))
        _write_roar(shape, dest)

    shape = _shape(seed=0x5CA1AB1E)
    roar = resolve_cohort_roar(
        tmp_path,
        shape,
        simulation_version="9.9.9",
        generator=generator,
    )

    assert len(calls) == 1
    assert calls[0][0] == shape
    assert roar.name == "dataset.roar"
    assert roar.is_dir()
    assert (roar / "placeholder").is_file()

    cache_dir = roar.parent
    assert cache_dir.parent == tmp_path / "synth-cohort"
    assert cache_dir.name == shape.cache_key("9.9.9")
    recorded = json.loads((cache_dir / "cohort.json").read_text(encoding="utf-8"))
    assert recorded["simulation_version"] == "9.9.9"
    assert recorded["shape"]["seed"] == shape.seed
    assert recorded["shape"]["n_sites"] == shape.n_sites
    assert recorded["shape"]["n_individuals"] == shape.n_individuals
    assert recorded["shape"]["chromosome"] == shape.chromosome
    assert recorded["shape"]["sequence_length"] == shape.sequence_length


def test_hit_does_not_call_generator(tmp_path: Path) -> None:
    calls = {"n": 0}

    def generator(shape: CohortShape, dest: Path) -> None:
        calls["n"] += 1
        _write_roar(shape, dest)

    shape = _shape()
    first = resolve_cohort_roar(
        tmp_path, shape, simulation_version="1.0.0", generator=generator
    )
    second = resolve_cohort_roar(
        tmp_path, shape, simulation_version="1.0.0", generator=generator
    )

    assert calls["n"] == 1
    assert second == first
    assert first.is_dir()


def test_cli_sha_is_not_in_the_key() -> None:
    parameters = inspect.signature(CohortShape.cache_key).parameters
    names = {name.lower() for name in parameters}
    assert "sha" not in names
    assert "commit" not in names
    assert "cli_sha" not in names
    assert set(parameters) == {"self", "simulation_version"}

    shape = SYNTH_BENCH_SHAPE
    assert shape.n_individuals == 20_000
    assert shape.n_sites == 20_000
    assert shape.chromosome == "chr1"
    assert shape.sequence_length == 20_000_000
    assert shape.seed == 0x5CA1AB1E
    assert shape.cache_key("0.1.0") == shape.cache_key("0.1.0")


def test_generator_failure_is_not_a_hit(tmp_path: Path) -> None:
    calls = {"n": 0}

    def failing(shape: CohortShape, dest: Path) -> None:
        calls["n"] += 1
        (dest / "partial.trees").write_text("partial", encoding="utf-8")
        raise RuntimeError("generation failed")

    shape = _shape()
    with pytest.raises(RuntimeError, match="generation failed"):
        resolve_cohort_roar(
            tmp_path, shape, simulation_version="1.0.0", generator=failing
        )

    assert calls["n"] == 1
    published = [
        path
        for path in (tmp_path / "synth-cohort").iterdir()
        if not path.name.startswith(".")
    ]
    assert published == []

    def succeeding(shape: CohortShape, dest: Path) -> None:
        calls["n"] += 1
        _write_roar(shape, dest)

    roar = resolve_cohort_roar(
        tmp_path, shape, simulation_version="1.0.0", generator=succeeding
    )
    assert calls["n"] == 2
    assert roar.is_dir()
    assert not list((tmp_path / "synth-cohort").glob(".*staging*"))


def test_missing_simulation_version_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import empiroar.e2e.shared.cohort as cohort

    def missing(_name: str) -> str:
        raise PackageNotFoundError("empiroar-simulation")

    monkeypatch.setattr(cohort.importlib.metadata, "version", missing)
    calls = {"n": 0}

    def generator(shape: CohortShape, dest: Path) -> None:
        calls["n"] += 1
        _write_roar(shape, dest)

    with pytest.raises(cohort.CohortGenerationError, match="empiroar-simulation"):
        resolve_cohort_roar(tmp_path, _shape(), generator=generator)

    assert calls["n"] == 0
    assert (
        not (tmp_path / "synth-cohort").exists()
        or list((tmp_path / "synth-cohort").iterdir()) == []
    )


class _FakeTree:
    """Records the site ids ``delete_sites`` was asked to drop.

    Indexing the mutation table by site id is wrong: a mutation row's site
    column is a site id, and parents have to be renumbered. ``delete_sites``
    is the operation that does both.
    """

    def __init__(self, n_sites: int) -> None:
        self.num_sites = n_sites
        self.dropped: list[int] | None = None

    def delete_sites(self, drop: list[int]) -> _FakeTree:
        self.dropped = list(drop)
        kept = _FakeTree(self.num_sites - len(drop))
        return kept


def test_keep_site_count_drops_sites_past_the_prefix() -> None:
    drawn = _FakeTree(5)
    kept = _keep_site_count(drawn, 3)
    assert kept.num_sites == 3
    assert drawn.dropped == [3, 4]


def test_keep_site_count_refuses_a_short_draw() -> None:
    with pytest.raises(CohortGenerationError, match="undershot"):
        _keep_site_count(_FakeTree(2), 3)

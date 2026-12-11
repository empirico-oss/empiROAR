"""What each ``empiroar gwas`` run reads; an ``ExternalArm`` names no dataset in this package."""

from __future__ import annotations

import re
import shlex
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from math import inf
from pathlib import Path

from phenotype_slices_bench.digest import sha256_file
from phenotype_slices_bench.fixture import MIXED, TRAIT_TYPES, Fixture, FixtureSpec
from phenotype_slices_bench.fixture import check_trait, chromosome_names, phenotype_ids

FORCED_P = "0.5"
CORRECTIONS: dict[str, tuple[str, ...]] = {
    "default": (),
    "spa": ("--binary-correction", "spa"),
    "forced-firth": tuple(
        f"--fet-min-cell-count 0 --firth-threshold {FORCED_P} --fet-max-mac 0".split()
    ),
    "forced-spa": tuple(
        f"--fet-min-cell-count 0 --binary-correction spa --spa-pthresh {FORCED_P} "
        "--fet-max-mac 0".split()
    ),
}
# `FixtureSpec` missingness fields per profile; a profile other than "none" names
# its arms. `miss`: 2.5% of samples missing per QT trait (disjoint up to P = 40),
# two traits half missing, 1% of genotype calls missing, 20% rare variants.
# `miss30`: 30% of samples missing per QT trait, at random, so each cohort is
# about 70% of the union of cohorts and stays in the gwas kernel's shared-walk
# group, which admits a trait down to 2/3 of the union.
MISSINGNESS: dict[str, dict[str, float]] = {
    "none": {},
    "miss": {
        "trait_missing_fraction": 0.025,
        "heavy_missing_traits": 2,
        "genotype_missing_rate": 0.01,
        "rare_variant_fraction": 0.2,
    },
    "miss30": {"random_missing_fraction": 0.3},
}
RESOURCE_PROFILE_INTERVAL = "0.2"
# `MemoryBudget::from_str` in crates/empiroar-gwas/src/slice_cost_model.rs:
# `auto`, or ASCII digits with an optional fraction and a `G` or `GiB` suffix,
# any ASCII case, positive and below 2^34 GiB.
_MEMORY_BUDGET = re.compile(r"auto|([0-9]+(?:\.[0-9]+)?)(?:gib|g)?", re.I | re.A)
_MAX_BUDGET_GIB = float(1 << 34)


def _is_memory_budget(value: str) -> bool:
    match = _MEMORY_BUDGET.fullmatch(value)
    return match is not None and (
        match[1] is None or 0.0 < float(match[1]) < _MAX_BUDGET_GIB
    )


@dataclass(frozen=True)
class Arm:
    trait: str
    phenotypes: int
    chromosomes: int
    width: int | None = None
    loco: bool = False
    correction: str = "default"
    sample_sets: int = 1
    samples: int | None = None
    missingness: str = "none"
    memory_budget: str | None = None

    def __post_init__(self) -> None:
        check_trait(self.trait, self.phenotypes)
        if self.missingness != "none" and self.trait != "qt":
            raise ValueError("the missingness fixture covers quantitative traits only")
        if self.width is not None and self.width < 1:
            raise ValueError(f"an arm's width is at least 1, got {self.width}")
        if self.width is not None and self.memory_budget is not None:
            raise ValueError("an arm sets a width or a memory budget, not both")
        if self.memory_budget is not None and not _is_memory_budget(self.memory_budget):
            raise ValueError(
                "an arm's memory budget is a positive size in GiB below 2^34 "
                f"(48, 12.5, 48G or 48GiB) or auto, got {self.memory_budget!r}"
            )

    @property
    def name(self) -> str:
        if self.width is not None:
            slicing = f"w{self.width}"
        elif self.memory_budget is not None:
            slicing = f"b{self.memory_budget}"
        else:
            slicing = "unbatched"
        parts = [
            self.trait,
            f"p{self.phenotypes}",
            slicing,
            f"c{self.chromosomes}",
            f"a{self.sample_sets}",
        ]
        if self.samples is not None:
            parts.append(f"n{self.samples}")
        if self.loco:
            parts.append("loco")
        if self.correction != "default":
            parts.append(self.correction)
        if self.missingness != "none":
            parts.append(self.missingness)
        return "-".join(parts)

    def description(self) -> dict[str, object]:
        """The arm's fields, without ``memory_budget`` when it is unset."""
        fields = asdict(self)
        if self.memory_budget is None:
            del fields["memory_budget"]
        return fields

    def fixture_spec(self, base: FixtureSpec) -> FixtureSpec:
        spec = base if self.samples is None else replace(base, n_samples=self.samples)
        if self.chromosomes > spec.n_chromosomes:
            spec = replace(spec, n_chromosomes=self.chromosomes)
        return replace(spec, **MISSINGNESS[self.missingness])

    def dataset_args(self, fixture: Fixture) -> list[str]:
        args = [
            "--genetic-data",
            str(fixture.genetic_data),
            "--phenotype-data",
            str(fixture.phenotype_data(self.trait, self.phenotypes)),
            "--covariate-data",
            str(fixture.covariate_data),
            "--covariates",
            ",".join(fixture.spec.covariate_names),
            "--phenotypes",
            ",".join(phenotype_ids(self.trait, self.phenotypes)),
            *(() if self.trait == MIXED else ("--trait-type", TRAIT_TYPES[self.trait])),
            "--target-chromosomes",
            ",".join(chromosome_names(self.chromosomes)),
            *CORRECTIONS[self.correction],
        ]
        if self.width is not None:
            args += ["--phenotype-batch-size", str(self.width)]
        if self.memory_budget is not None:
            args += ["--memory-budget", self.memory_budget]
        if self.loco or self.sample_sets > 1:
            for set_id, path in fixture.sample_sets(self.sample_sets):
                args += ["--sample-set", f"{set_id}={path}"]
        if self.loco:
            root = fixture.loco_root(
                self.trait, self.phenotypes, self.chromosomes, self.sample_sets
            )
            args += ["--loco-root", str(root)]
        return args


@dataclass(frozen=True)
class ExternalArm:
    """A real-data arm: ``gwas`` dataset and test flags read from ``args_file``."""

    name: str
    args_file: Path

    def dataset_args(self) -> list[str]:
        return shlex.split(self.args_file.read_text(), comments=True)

    def description(self) -> dict[str, str]:
        """The args file's name and digest only: its contents name real data."""
        return {
            "external_args_file": self.args_file.name,
            "sha256": sha256_file(self.args_file),
        }


def command(
    empiroar: Path, dataset_args: list[str], run_dir: Path, threads: int
) -> list[str]:
    measurement_flags = (
        "--write-mode overwrite --run-id bench --resource-profile "
        f"--resource-profile-interval {RESOURCE_PROFILE_INTERVAL}"
    )
    return [
        *(str(empiroar), "--threads", str(threads), "gwas", *dataset_args),
        *("--output", str(run_dir / "out"), "--working-dir", str(run_dir / "staging")),
        *measurement_flags.split(),
        *("--resource-profile-output-timeseries", str(timeseries_path(run_dir))),
    ]


def timeseries_path(run_dir: Path) -> Path:
    return run_dir / "resource_profile.parquet"


def _missingness_arms(profile: str) -> tuple[Arm, ...]:
    return tuple(
        Arm("qt", p, 4, width=w, missingness=profile)
        for p in (8, 32)
        for w in (8, None)
    )


ARM_SETS: dict[str, tuple[Arm, ...]] = {
    "smoke": tuple(Arm(t, 2, 1, samples=2_000) for t in TRAIT_TYPES),
    "loco": tuple(
        Arm(t, 8, 4, width=8, loco=loco) for t in TRAIT_TYPES for loco in (False, True)
    ),
    "c-slope": tuple(Arm("qt", 8, c, width=8) for c in (1, 2, 4, 8, 16)),
    "p-slope": (
        *(Arm("qt", p, 2, width=8) for p in (8, 64, 256)),
        *(Arm("qt", p, 4, width=8, loco=True) for p in (8, 64, 256)),
    ),
    "width": tuple(Arm("qt", 32, 4, width=w) for w in (1, 8, None)),
    "samples": tuple(
        Arm("qt", 8, 2, width=8, samples=None if n == FixtureSpec.n_samples else n)
        for n in (25_000, 50_000, 100_000)
    ),
    "miss": _missingness_arms("miss"),
    "miss30": _missingness_arms("miss30"),
    "passes": tuple(Arm("bt", 64, 2, width=8, sample_sets=a) for a in (1, 3)),
    "bt-modes": tuple(Arm("bt", 8, 2, width=8, correction=c) for c in CORRECTIONS),
    "control-plane": tuple(Arm("qt", 256, 16, width=8, sample_sets=a) for a in (1, 3)),
    "scale": (Arm(MIXED, 4000, 22, samples=100_000, memory_budget="auto"),),
    "scale-loco": (
        Arm("qt", 1000, 22, samples=100_000, loco=True, memory_budget="auto"),
    ),
    "n-linear": (
        *(Arm("qt", 32, 4, width=w) for w in (1, 2, 4, 8, 16, 32)),
        Arm("qt", 32, 4, memory_budget="auto"),
    ),
}


_ARMS_BY_NAME = {arm.name: arm for arms in ARM_SETS.values() for arm in arms}


def resolve_arms(tokens: list[str]) -> list[Arm]:
    """Arm-set names or arm names, in order, without duplicates."""
    selected: dict[str, Arm] = {}
    for token in tokens:
        if token in ARM_SETS:
            arms = ARM_SETS[token]
        elif token in _ARMS_BY_NAME:
            arms = (_ARMS_BY_NAME[token],)
        else:
            raise ValueError(f"unknown arm {token!r}; sets: {sorted(ARM_SETS)}")
        selected.update((arm.name, arm) for arm in arms)
    return list(selected.values())


def width_pairs(names: Iterable[str]) -> list[tuple[Arm, Arm]]:
    """Each pair of the named arms that differ only in width or memory budget,
    the narrower first.

    A budget arm sorts after every width and before unbatched, the widest. A
    name outside ``ARM_SETS``, such as an external arm's, pairs with nothing.
    """
    groups: dict[Arm, list[Arm]] = {}
    for name in sorted(set(names) & _ARMS_BY_NAME.keys()):
        arm = _ARMS_BY_NAME[name]
        groups.setdefault(replace(arm, width=None, memory_budget=None), []).append(arm)
    return [
        pair
        for arms in groups.values()
        for pair in combinations(sorted(arms, key=_slice_order), 2)
    ]


def _slice_order(arm: Arm) -> tuple[float, bool]:
    return (inf if arm.width is None else arm.width, arm.memory_budget is None)

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from phenotype_slices_bench import fixture as fixture_module
from phenotype_slices_bench.arms import ARM_SETS, MISSINGNESS, Arm, resolve_arms
from phenotype_slices_bench.arms import width_pairs
from phenotype_slices_bench.fixture import Fixture, FixtureSpec, missing_samples
from phenotype_slices_bench.fixture import write_inputs

SMALL = FixtureSpec(
    n_samples=40, n_chromosomes=4, variants_per_chromosome=4, n_covariates=2
)

_MISSINGNESS_FIELDS = (
    "trait_missing_fraction",
    "heavy_missing_traits",
    "random_missing_fraction",
    "genotype_missing_rate",
    "rare_variant_fraction",
)


@pytest.mark.parametrize("profile", ["miss", "miss30"])
def test_a_missingness_set_is_qt_p8_and_p32_at_c4_with_width_8_and_unbatched(
    profile: str,
) -> None:
    assert [arm.name for arm in ARM_SETS[profile]] == [
        f"qt-p8-w8-c4-a1-{profile}",
        f"qt-p8-unbatched-c4-a1-{profile}",
        f"qt-p32-w8-c4-a1-{profile}",
        f"qt-p32-unbatched-c4-a1-{profile}",
    ]


def test_an_arm_name_identifies_one_arm() -> None:
    arms = {arm for members in ARM_SETS.values() for arm in members}
    assert len({arm.name for arm in arms}) == len(arms)
    assert resolve_arms(["qt-p32-unbatched-c4-a1"]) == [Arm("qt", 32, 4)]
    assert [arm.name for arm in resolve_arms(["width"])] == [
        "qt-p32-w1-c4-a1",
        "qt-p32-w8-c4-a1",
        "qt-p32-unbatched-c4-a1",
    ]


@pytest.mark.parametrize("profile", ["miss", "miss30"])
def test_only_missingness_arms_change_the_fixture_spec(profile: str) -> None:
    plain = Arm("qt", 8, 4, width=8)
    missing = replace(plain, missingness=profile)
    assert plain.fixture_spec(SMALL) == SMALL
    spec = missing.fixture_spec(SMALL)
    assert spec == replace(SMALL, **MISSINGNESS[profile]) != SMALL
    assert replace(spec, **dict.fromkeys(_MISSINGNESS_FIELDS, 0)) == replace(
        SMALL, **dict.fromkeys(_MISSINGNESS_FIELDS, 0)
    )
    assert missing.fixture_spec(replace(SMALL, n_samples=10)).n_samples == 10


def test_the_miss30_profile_keeps_every_cohort_in_the_shared_walk_group() -> None:
    # The gwas kernel groups a QT trait while its cohort is at least 2/3 of the
    # group's union of cohorts; miss30 sits just inside that.
    spec = Arm("qt", 8, 4, missingness="miss30").fixture_spec(FixtureSpec())
    for phenotypes in (8, 32):
        present = np.ones((phenotypes, spec.n_samples), dtype=bool)
        for index in range(phenotypes):
            present[index, missing_samples(spec, index)] = False
        fraction = present.sum(axis=1) / present.any(axis=0).sum()
        assert 2 / 3 <= fraction.min() and fraction.max() < 0.75


def test_a_miss_arm_reads_the_missingness_fixture(tmp_path: Path) -> None:
    arm = Arm("qt", 8, 4, width=8, missingness="miss")
    spec = arm.fixture_spec(SMALL)
    write_inputs(spec, tmp_path)
    args = arm.dataset_args(Fixture(tmp_path, spec))
    assert args[args.index("--phenotype-data") + 1].endswith("phenotypes_qt_p8.parquet")
    assert args[args.index("--phenotype-batch-size") + 1] == "8"
    assert args[args.index("--trait-type") + 1] == "quantitative"
    unbatched = replace(arm, width=None).dataset_args(Fixture(tmp_path, spec))
    assert "--phenotype-batch-size" not in unbatched


def test_the_missingness_fixture_is_quantitative_only() -> None:
    with pytest.raises(ValueError, match="quantitative"):
        Arm("bt", 8, 4, missingness="miss30")


def test_the_scale_sets_and_n_linear_name_their_budget_and_width() -> None:
    assert [arm.name for arm in resolve_arms(["scale"])] == [
        "mixed-p4000-bauto-c22-a1-n100000"
    ]
    assert [arm.name for arm in ARM_SETS["scale-loco"]] == [
        "qt-p1000-bauto-c22-a1-n100000-loco"
    ]
    assert [arm.name for arm in ARM_SETS["n-linear"]] == [
        *(f"qt-p32-w{w}-c4-a1" for w in (1, 2, 4, 8, 16, 32)),
        "qt-p32-bauto-c4-a1",
    ]


def test_arms_shared_by_the_width_and_n_linear_sets_resolve_once() -> None:
    names = [arm.name for arm in resolve_arms(["width", "n-linear"])]
    assert names == [
        "qt-p32-w1-c4-a1",
        "qt-p32-w8-c4-a1",
        "qt-p32-unbatched-c4-a1",
        *(f"qt-p32-w{w}-c4-a1" for w in (2, 4, 16, 32)),
        "qt-p32-bauto-c4-a1",
    ]
    assert resolve_arms(["qt-p32-w8-c4-a1"]) == [Arm("qt", 32, 4, width=8)]


def test_a_budget_arm_pairs_with_the_widths_and_unbatched_of_its_shape() -> None:
    sets = ("n-linear", "width", "scale", "scale-loco")
    pairs = width_pairs(arm.name for arm in resolve_arms(list(sets)))
    assert len(pairs) == 28
    assert [(a.name, b.name) for a, b in pairs if "bauto" in a.name + b.name] == [
        *((f"qt-p32-w{w}-c4-a1", "qt-p32-bauto-c4-a1") for w in (1, 2, 4, 8, 16, 32)),
        ("qt-p32-bauto-c4-a1", "qt-p32-unbatched-c4-a1"),
    ]


def _dataset_args(arm: Arm, root: Path) -> list[str]:
    spec = arm.fixture_spec(SMALL)
    write_inputs(spec, root)
    return arm.dataset_args(Fixture(root, spec))


_COMMON = [
    *("--genetic-data", "{root}/cohort.roar"),
    *("--phenotype-data", "{root}/phenotypes_qt_p8.parquet"),
    *("--covariate-data", "{root}/covariates.parquet"),
    *("--covariates", "cov_00,cov_01"),
]


@pytest.mark.parametrize(
    ("arm", "expected"),
    [
        (
            Arm("qt", 8, 2, width=8),
            [
                *_COMMON,
                "--phenotypes",
                ",".join(f"qt_000{i}" for i in range(8)),
                *("--trait-type", "quantitative"),
                *("--target-chromosomes", "chr1,chr2"),
                *("--phenotype-batch-size", "8"),
            ],
        ),
        (
            Arm("bt", 2, 1, samples=2_000),
            [
                *_COMMON[:2],
                *("--phenotype-data", "{root}/phenotypes_bt_p2.parquet"),
                *_COMMON[4:],
                *("--phenotypes", "bt_0000,bt_0001"),
                *("--trait-type", "binary"),
                *("--target-chromosomes", "chr1"),
            ],
        ),
        (
            Arm("qt", 4, 3, width=2, loco=True, sample_sets=3),
            [
                *_COMMON[:2],
                *("--phenotype-data", "{root}/phenotypes_qt_p4.parquet"),
                *_COMMON[4:],
                *("--phenotypes", "qt_0000,qt_0001,qt_0002,qt_0003"),
                *("--trait-type", "quantitative"),
                *("--target-chromosomes", "chr1,chr2,chr3"),
                *("--phenotype-batch-size", "2"),
                *("--sample-set", "pop0={root}/sample_set_0_of_3.txt"),
                *("--sample-set", "pop1={root}/sample_set_1_of_3.txt"),
                *("--sample-set", "pop2={root}/sample_set_2_of_3.txt"),
                *("--loco-root", "{root}/loco_qt_p4_c3_a3"),
            ],
        ),
        (
            ARM_SETS["bt-modes"][3],
            [
                *_COMMON[:2],
                *("--phenotype-data", "{root}/phenotypes_bt_p8.parquet"),
                *_COMMON[4:],
                "--phenotypes",
                ",".join(f"bt_000{i}" for i in range(8)),
                *("--trait-type", "binary"),
                *("--target-chromosomes", "chr1,chr2"),
                *("--fet-min-cell-count", "0"),
                *("--binary-correction", "spa"),
                *("--spa-pthresh", "0.5"),
                *("--fet-max-mac", "0"),
                *("--phenotype-batch-size", "8"),
            ],
        ),
        (
            ARM_SETS["miss"][0],
            [
                *_COMMON,
                "--phenotypes",
                ",".join(f"qt_000{i}" for i in range(8)),
                *("--trait-type", "quantitative"),
                *("--target-chromosomes", "chr1,chr2,chr3,chr4"),
                *("--phenotype-batch-size", "8"),
            ],
        ),
    ],
    ids=lambda value: value.name if isinstance(value, Arm) else "",
)
def test_existing_arms_keep_their_argv(
    arm: Arm, expected: list[str], tmp_path: Path
) -> None:
    args = _dataset_args(arm, tmp_path)
    assert [a.replace(str(tmp_path), "{root}") for a in args] == expected


def test_the_n_linear_budget_arm_argv(tmp_path: Path) -> None:
    [arm] = [a for a in ARM_SETS["n-linear"] if a.memory_budget is not None]
    args = _dataset_args(arm, tmp_path)
    assert [a.replace(str(tmp_path), "{root}") for a in args] == [
        *_COMMON[:2],
        *("--phenotype-data", "{root}/phenotypes_qt_p32.parquet"),
        *_COMMON[4:],
        *("--phenotypes", ",".join(f"qt_{i:04d}" for i in range(32))),
        *("--trait-type", "quantitative"),
        *("--target-chromosomes", "chr1,chr2,chr3,chr4"),
        *("--memory-budget", "auto"),
    ]


def test_the_scale_arm_argv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        fixture_module, "write_phenotypes", lambda *args: args[-1].touch()
    )
    [arm] = ARM_SETS["scale"]
    spec = arm.fixture_spec(FixtureSpec())
    args = arm.dataset_args(Fixture(tmp_path, spec))
    assert [a.replace(str(tmp_path), "{root}") for a in args] == [
        *("--genetic-data", "{root}/cohort.roar"),
        *("--phenotype-data", "{root}/phenotypes_mixed_p4000.parquet"),
        *("--covariate-data", "{root}/covariates.parquet"),
        *("--covariates", ",".join(f"cov_{i:02d}" for i in range(20))),
        "--phenotypes",
        ",".join(f"{t}_{i:04d}" for t in ("qt", "bt") for i in range(2000)),
        *("--target-chromosomes", ",".join(f"chr{c}" for c in range(1, 23))),
        *("--memory-budget", "auto"),
    ]


def test_the_scale_sets_share_one_fixture() -> None:
    base = FixtureSpec()
    assert ARM_SETS["scale"][0].fixture_spec(base) == ARM_SETS["scale-loco"][
        0
    ].fixture_spec(base)


def test_an_arm_without_a_budget_describes_itself_without_one() -> None:
    assert Arm("qt", 8, 2, width=8).description() == {
        "trait": "qt",
        "phenotypes": 8,
        "chromosomes": 2,
        "width": 8,
        "loco": False,
        "correction": "default",
        "sample_sets": 1,
        "samples": None,
        "missingness": "none",
    }
    budget = Arm("qt", 8, 2, memory_budget="auto").description()
    assert (budget["width"], budget["memory_budget"]) == (None, "auto")


@pytest.mark.parametrize(
    ("trait", "phenotypes", "width", "budget", "match"),
    [
        ("mixed", 3, None, None, "binary"),
        ("xx", 2, None, None, "trait"),
        ("qt", 2, 0, None, "width"),
        *(
            ("qt", 2, None, budget, "memory budget")
            for budget in (
                *("", "0", "0.0", "-1", "+48", "1e3", ".5", "48.", " 48", "48 GB"),
                *("48GB", "48M", "GiB", "nan", "inf", "４８", "48Gİb", "autos"),
                "17179869184",
            )
        ),
    ],
)
def test_an_invalid_arm_is_refused_at_construction(
    trait: str, phenotypes: int, width: int | None, budget: str | None, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        Arm(trait, phenotypes, 2, width=width, memory_budget=budget)


@pytest.mark.parametrize(
    "budget",
    ["auto", "AUTO", "48", "12.5", "48G", "48g", "48GiB", "48gib", "17179869183"],
)
def test_an_arm_takes_each_budget_spelling_gwas_parses(budget: str) -> None:
    assert Arm("qt", 2, 2, memory_budget=budget).memory_budget == budget


def test_a_budget_arm_passes_the_budget_and_no_batch_size(tmp_path: Path) -> None:
    args = _dataset_args(Arm("qt", 4, 2, memory_budget="auto"), tmp_path)
    assert args[args.index("--memory-budget") + 1] == "auto"
    assert "--phenotype-batch-size" not in args


def test_an_arm_takes_a_width_or_a_budget_not_both() -> None:
    with pytest.raises(ValueError, match="width"):
        Arm("qt", 4, 2, width=2, memory_budget="auto")


def test_a_mixed_arm_lets_gwas_detect_each_trait_type(tmp_path: Path) -> None:
    args = _dataset_args(Arm("mixed", 4, 2, width=2), tmp_path)
    assert "--trait-type" not in args
    assert args[args.index("--phenotypes") + 1] == "qt_0000,qt_0001,bt_0000,bt_0001"
    assert args[args.index("--phenotype-data") + 1].endswith(
        "phenotypes_mixed_p4.parquet"
    )


def test_only_arms_past_the_fixture_chromosomes_raise_them() -> None:
    base = FixtureSpec()
    assert Arm("qt", 8, 22).fixture_spec(base) == replace(base, n_chromosomes=22)
    assert Arm("qt", 8, 3).fixture_spec(SMALL) == SMALL
    for arm in (a for arms in ARM_SETS.values() for a in arms):
        if arm.chromosomes <= base.n_chromosomes:
            assert arm.fixture_spec(base).n_chromosomes == base.n_chromosomes


def test_width_pairs_pair_arms_that_differ_only_in_width_narrower_first() -> None:
    names = [
        "qt-p32-unbatched-c4-a1-miss30",
        *(arm.name for arm in ARM_SETS["width"]),
        "qt-p32-w8-c4-a1-miss30",
        "qt-p8-w8-c4-a1-miss30",
        "external-arm",
    ]
    assert [(a.name, b.name) for a, b in width_pairs(names)] == [
        ("qt-p32-w1-c4-a1", "qt-p32-w8-c4-a1"),
        ("qt-p32-w1-c4-a1", "qt-p32-unbatched-c4-a1"),
        ("qt-p32-w8-c4-a1", "qt-p32-unbatched-c4-a1"),
        ("qt-p32-w8-c4-a1-miss30", "qt-p32-unbatched-c4-a1-miss30"),
    ]

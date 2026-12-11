"""pheno-assoc phenotype-grid perf case.

Runs pheno-assoc over a self-generated N-predictor x M-response grid at two
block sizes, across a fast 3x2 smoke shape and a 25x25 grid (625 pairs). The
25x25 x b1 asset is the stress point: many small tiles on both axes. Records
duration_seconds per (grid_size, block_size) for history and, once promoted,
guards regression; a baseline-free row-count check keeps the case self-checking
on first run.
"""

from __future__ import annotations

from empiroar.e2e.cases.pheno_assoc_grid_perf.checks import (
    PhenoAssocDuration,
    PhenoAssocGridRows,
)
from empiroar.e2e.cases.pheno_assoc_grid_perf.invocation import (
    BLOCK_SIZE_AXIS,
    BLOCK_SIZES,
    GRID_SIZE_AXIS,
    GRID_SIZES,
    PhenoAssocGridStrategy,
)
from empiroar.testkit.core.primitives import (
    Axis,
    CheckSpec,
    Grid,
    TestCase,
)

_PRIMARY_OUTPUT = "pheno_assoc_results"


def pheno_assoc_grid_perf_case() -> TestCase:
    return TestCase.from_strategies(
        name="pheno_assoc_grid_perf",
        strategies=(PhenoAssocGridStrategy(),),
        datasets={},
        grid=Grid(
            axes=(
                Axis(
                    GRID_SIZE_AXIS,
                    values=tuple(GRID_SIZES.keys()),
                    tools=("pheno-assoc",),
                    label="grid",
                ),
                Axis(
                    BLOCK_SIZE_AXIS,
                    values=tuple(BLOCK_SIZES.keys()),
                    tools=("pheno-assoc",),
                    label="block",
                ),
            ),
            exclude=(),
        ),
        labels={
            "area": "pheno-assoc",
            "case": "pheno_assoc_grid_perf",
            "speed": "slow",
            # Dagster group names reject hyphens; the tool identity stays
            # "pheno-assoc" but the asset group uses this valid alias.
            "suite": "pheno_assoc",
        },
        description=(
            "pheno-assoc over a self-generated phenotype grid (3x2 smoke, 25x25 "
            "= 625 pairs) at block sizes b1/b8; records duration_seconds per "
            "(grid_size, block_size) and asserts row-count self-consistency."
        ),
        checks=(
            CheckSpec(
                name="pheno_assoc_grid_rows",
                check=PhenoAssocGridRows(),
                kind="assessment",
                primary_output=_PRIMARY_OUTPUT,
                compare_to_baseline=False,
                blocking=True,
            ),
            CheckSpec(
                name="pheno_assoc_duration",
                check=PhenoAssocDuration(),
                kind="assessment",
                primary_output=_PRIMARY_OUTPUT,
                compare_to_baseline=True,
                baseline_kind="performance",
            ),
        ),
    )

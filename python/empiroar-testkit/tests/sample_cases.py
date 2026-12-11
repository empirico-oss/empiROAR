"""Synthetic gridded TestCase builders for framework registry tests.

Minimal multi-tool, single-axis gridded ``TestCase`` builder for framework
registry tests. The registry tests assert *relative* invariants (registered
vs. direct asset counts, duplicate detection, reset clears state), so any
realistic gridded multi-tool case suffices; this one reuses the sample
``sample``-variant strategies over a single synthetic ``trait`` axis with
explicit synthetic dataset refs (no dependency on the repo e2e catalog).

The ``trait`` axis uses ``binary`` and ``quantitative`` because the sample
``WgrInvocationStrategy`` passes the axis value straight to
``WgrConfig.trait_type``.
"""

from __future__ import annotations

from sample_strategies import (
    ConvertInvocationStrategy,
    GwasInvocationStrategy,
    WgrInvocationStrategy,
)
from empiroar.testkit.core.primitives import Axis, DatasetRef, Grid, TestCase


def _sample_datasets() -> dict[str, DatasetRef]:
    return {
        "source": DatasetRef.parse("sample-source@v1"),
        "phenotype": DatasetRef.parse("sample-phenotype@v1"),
    }


# WGR-valid trait types; the sample wgr strategy feeds these straight to
# WgrConfig.trait_type. Two values preserve the gridded-case cardinality the
# registry tests assert against.
_SAMPLE_TRAIT_VALUES = ("binary", "quantitative")


def sample_gridded_case(
    *,
    name: str = "sample_gridded_case",
) -> TestCase:
    return TestCase.from_strategies(
        name=name,
        strategies=(
            ConvertInvocationStrategy(),
            WgrInvocationStrategy(),
            GwasInvocationStrategy(),
        ),
        datasets=_sample_datasets(),
        grid=Grid(
            axes=(
                Axis(
                    "trait",
                    values=_SAMPLE_TRAIT_VALUES,
                    tools=("wgr", "gwas"),
                    label="trait",
                ),
            ),
        ),
    )

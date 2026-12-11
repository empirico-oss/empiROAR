"""pheno-assoc grid strategy: fit an N-predictor x M-response phenotype grid.

Generates a self-contained predictor/response/covariate trio (no upstream
dataset) sized by the ``grid_size`` axis, then runs pheno-assoc at the
``block_size`` axis value with resource profiling on so history captures a
per-(grid_size, block_size) latency/memory signal.

The two axes together exercise multi-tile streaming on both column axes (a
small block over a 25x25 grid yields several predictor and response tiles) and
give an end-to-end block-size comparison. As with the convert scaling case, an
in-process run shares one global rayon pool, so block-size *wall-clock* deltas
are only meaningful across separate processes; in-process runs demonstrate
correctness and record timings.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import ClassVar

from upath import UPath

from empiroar.e2e.cases.pheno_assoc_grid_perf.fixtures import GridSpec, write_grid_trio
from empiroar.core import PhenoAssocConfig
from empiroar.testkit.core.invokers import (
    BasePhenoAssocInvocationStrategy,
    BuildContext,
    ToolSpec,
)
from empiroar.testkit.core.paths import PathLike, to_upath
from empiroar.testkit.core.primitives import FrozenModel, OutputSpec

PHENO_ASSOC_GRID_VARIANT = "grid_perf"
GRID_SIZE_AXIS = "grid_size"
BLOCK_SIZE_AXIS = "block_size"

# Samples per grid value. Large enough that the 10^2-scale pair fits dominate
# runtime (a real perf signal), small enough to stay CI-fast.
_N_SAMPLES = 50_000

# grid_size axis value -> (n_predictors, n_responses). "3x2" is a fast smoke
# shape; "25x25" is the 625-pair grid that exercises multi-tile streaming.
GRID_SIZES: dict[str, tuple[int, int]] = {
    "3x2": (3, 2),
    "25x25": (25, 25),
}

# block_size axis value -> columns per streamed block on each axis.
BLOCK_SIZES: dict[str, int] = {
    "b1": 1,
    "b8": 8,
}


def grid_spec_for(axis_value: str) -> GridSpec:
    try:
        n_predictors, n_responses = GRID_SIZES[axis_value]
    except KeyError as exc:
        raise ValueError(f"unknown grid_size axis value {axis_value!r}") from exc
    return GridSpec(
        n_predictors=n_predictors, n_responses=n_responses, n_samples=_N_SAMPLES
    )


def block_size_for(axis_value: str) -> int:
    try:
        return BLOCK_SIZES[axis_value]
    except KeyError as exc:
        raise ValueError(f"unknown block_size axis value {axis_value!r}") from exc


def grid_inputs_root(out_dir: PathLike) -> UPath:
    """Return the sibling directory the generated fixture trio is written to.

    Fixtures are deliberately NOT nested under ``out_dir``: that is the
    pheno-assoc output root (write_mode "overwrite" would clobber inputs placed
    inside it), and the Dagster io manager owns that tree. The derivation
    composes ``parent / f"{name}__inputs"`` and so must preserve the scheme of a
    remote ``out_dir`` (``s3://``/``gs://``); ``pathlib.Path`` would collapse the
    authority's double slash to a relative ``s3:`` directory, so the root is
    coerced to :class:`upath.UPath`.
    """
    root = to_upath(out_dir)
    return root.parent / f"{root.name}__inputs"


class PhenoAssocGridParams(FrozenModel):
    threads: int | None = None


@dataclass(frozen=True, slots=True)
class PhenoAssocGridStrategy(BasePhenoAssocInvocationStrategy):
    """pheno-assoc over a self-generated phenotype grid at a chosen block size."""

    tool_defaults: PhenoAssocGridParams = field(default_factory=PhenoAssocGridParams)
    tool_emits: tuple[OutputSpec, ...] | None = None
    tool_inputs: Mapping[str, str] | None = None
    execution_label: str | None = None

    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="pheno-assoc",
        variant=PHENO_ASSOC_GRID_VARIANT,
        inputs={},
        emits=(OutputSpec("pheno_assoc_results"),),
        reads_axes=frozenset({GRID_SIZE_AXIS, BLOCK_SIZE_AXIS}),
        params_type=PhenoAssocGridParams,
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[PhenoAssocConfig]:
        params = self.params_from(ctx.exe)
        spec = grid_spec_for(ctx.axis_values[GRID_SIZE_AXIS])
        block_size = block_size_for(ctx.axis_values[BLOCK_SIZE_AXIS])

        # Generate the fixture trio in a sibling of the managed output dir, not
        # inside it: `out_dir` is the pheno-assoc output root (write_mode
        # "overwrite" would clobber inputs nested under it), and the Dagster io
        # manager owns that tree. ``ctx.out_dir`` may be an ``s3://``/``gs://``
        # URI, so the sibling is derived through UPath to preserve the scheme.
        inputs_root = grid_inputs_root(ctx.out_dir)
        inputs = write_grid_trio(inputs_root, spec)
        yield PhenoAssocConfig(
            str(inputs.predictor_dir),
            str(inputs.response_dir),
            ctx.out_dir,
            covariate_data=str(inputs.covariate_dir),
            covariates=["age"],
            sample_id_column="person_id",
            block_size=block_size,
            min_samples=10,
            normalize_predictors=False,
            normalize_responses=False,
            logistic_ols_fallback=True,
            write_mode="overwrite",
            threads=params.threads,
            resource_profile=True,
            resource_profile_interval=0.3,
            resource_profile_output_timeseries=ctx.resource_profile_timeseries,
        )

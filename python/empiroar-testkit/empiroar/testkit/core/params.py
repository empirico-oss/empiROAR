"""Per-tool invocation parameter models (CLI / pyo3 knobs)."""

from __future__ import annotations

from empiroar.testkit.core.primitives import FrozenModel


class ConvertParams(FrozenModel):
    threads: int | None = None
    rows_per_batch: int = 250
    batches_per_file: int = 2


class WgrParams(FrozenModel):
    threads: int | None = None
    block_size: int = 250


class GwasParams(FrozenModel):
    threads: int | None = None


class LdParams(FrozenModel):
    threads: int | None = None


class MrParams(FrozenModel):
    """Knobs for the experimental pairwise-MR tool.

    `instrument_p_threshold` is exposed and defaults *looser* than the engine's
    5e-8 because a small integration fixture rarely carries a genome-wide
    significant variant: at the production threshold such a case selects zero
    instruments, emits zero estimates, and passes while proving nothing. The case
    sets it explicitly, and the value is a property of the fixture rather than a
    recommendation.
    """

    threads: int | None = None
    instrument_p_threshold: float | None = None
    # `None` discovers every phenotype GWAS actually wrote under the sample set,
    # which is what makes the panel agree with the upstream row by construction
    # instead of restating its phenotype list here.
    traits: list[str] | None = None
    methods: list[str] | None = None

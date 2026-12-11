"""Strategies for the multicombo -> GWAS (LOCO) case.

WGR and GWAS run through the bindings like every other testkit tool. Multicombo
runs the CLI in a subprocess (settings ``empiroar.bin``, which must be built
with the ``experimental`` feature, the ``empiroar-cli`` default) because the
case asserts on the run's stderr summary line, which the bindings do not
return. Stderr lands beside the output, at :func:`multicombo_stderr_path`.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import ClassVar

from upath import UPath

from empiroar.core import GwasConfig, MulticomboConfig, WgrConfig
from empiroar.e2e.cases.multicombo_gwas_e2e.fixtures import (
    COMBOS_FILE,
    COVARIATE,
    PHENOTYPE,
    SAMPLE_ID_COLUMN,
    SAMPLE_SET,
    WGR_BLOCK_SIZE,
    inputs_root,
    write_cohort_inputs,
)
from empiroar.testkit.core.cli_argv import (
    argv,
    resolve_empiroar_bin,
    run_id_added_since,
    run_ids_in_metadata_dir,
)
from empiroar.testkit.core.invocation import RunRef
from empiroar.testkit.core.invokers import (
    BaseGwasInvocationStrategy,
    BaseWgrInvocationStrategy,
    BuildContext,
    InvocationStrategy,
    ToolSpec,
)
from empiroar.testkit.core.paths import PathLike
from empiroar.testkit.core.primitives import FrozenModel, OutputSpec
from empiroar.testkit.core.value_objects import CodeVersion
from empiroar.testkit.settings import get_settings

PLANTED_COHORT_VARIANT = "planted_cohort"
_MULTICOMBO_RUN_PREFIX = "multicombo_run__"


def multicombo_stderr_path(output: PathLike) -> UPath:
    return inputs_root(output) / "multicombo.stderr"


class ThreadsParams(FrozenModel):
    threads: int | None = None


class MulticomboParams(FrozenModel):
    missing_policy: str = "null-if-ambiguous"
    threads: int | None = None


@dataclass(frozen=True, slots=True)
class PlantedCohortWgrStrategy(BaseWgrInvocationStrategy):
    """Quantitative LOCO offsets for the planted ``qt`` phenotype."""

    tool_defaults: ThreadsParams = field(default_factory=ThreadsParams)
    tool_inputs: Mapping[str, str] | None = None
    tool_emits: tuple[OutputSpec, ...] | None = None
    execution_label: str | None = None

    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="wgr",
        variant=PLANTED_COHORT_VARIANT,
        inputs={"genetic": "$genetic", "planted": "$planted"},
        emits=(OutputSpec("loco_offsets"),),
        reads_axes=frozenset(),
        params_type=ThreadsParams,
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[WgrConfig]:
        params = self.params_from(ctx.exe)
        inputs = write_cohort_inputs(
            ctx.upstream_path("planted"), inputs_root(ctx.out_dir)
        )
        yield WgrConfig(
            ctx.upstream_path("genetic"),
            str(inputs.phenotype_dir),
            str(inputs.covariate_dir),
            ctx.out_dir,
            phenotypes=[PHENOTYPE],
            covariates=[COVARIATE],
            block_size=WGR_BLOCK_SIZE,
            trait_type="quantitative",
            sample_set_id=SAMPLE_SET,
            sample_id_column=SAMPLE_ID_COLUMN,
            write_mode="overwrite",
            threads=params.threads,
        )


@dataclass(frozen=True, slots=True)
class PlantedCohortGwasStrategy(BaseGwasInvocationStrategy):
    """Quantitative GWAS of ``qt`` on ``$genetic`` with the WGR LOCO offsets.

    Override ``genetic`` with ``@combos_dataset`` to test the combos instead
    of the source variants.
    """

    tool_defaults: ThreadsParams = field(default_factory=ThreadsParams)
    tool_inputs: Mapping[str, str] | None = None
    tool_emits: tuple[OutputSpec, ...] | None = None
    execution_label: str | None = None

    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="gwas",
        variant=PLANTED_COHORT_VARIANT,
        inputs={
            "genetic": "$genetic",
            "planted": "$planted",
            "offsets": "@loco_offsets",
        },
        emits=(OutputSpec("gwas_results"),),
        reads_axes=frozenset(),
        params_type=ThreadsParams,
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[GwasConfig]:
        params = self.params_from(ctx.exe)
        root = inputs_root(ctx.out_dir)
        inputs = write_cohort_inputs(ctx.upstream_path("planted"), root)
        yield GwasConfig(
            ctx.upstream_path("genetic"),
            str(inputs.phenotype_dir),
            ctx.out_dir,
            covariate_data=str(inputs.covariate_dir),
            covariates=[COVARIATE],
            phenotypes=[PHENOTYPE],
            trait_type="quantitative",
            loco_root=ctx.upstream_path("offsets"),
            sample_set={SAMPLE_SET: str(inputs.sample_set_file)},
            sample_id_column=SAMPLE_ID_COLUMN,
            working_dir=str(root / "staging"),
            write_mode="overwrite",
            threads=params.threads,
        )


@dataclass(frozen=True, slots=True)
class MulticomboCliStrategy(InvocationStrategy[MulticomboConfig]):
    """``empiroar experimental multicombo`` over the case's ``combos.jsonl``."""

    tool_defaults: MulticomboParams = field(default_factory=MulticomboParams)
    tool_inputs: Mapping[str, str] | None = None
    tool_emits: tuple[OutputSpec, ...] | None = None
    execution_label: str | None = None

    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="multicombo",
        variant="cli",
        inputs={"genetic": "$genetic"},
        emits=(OutputSpec("combos_dataset", "roar_dataset"),),
        reads_axes=frozenset(),
        params_type=MulticomboParams,
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[MulticomboConfig]:
        params = self.params_from(ctx.exe)
        yield MulticomboConfig(
            ctx.upstream_path("genetic"),
            str(COMBOS_FILE),
            ctx.out_dir,
            missing_policy=params.missing_policy,
            write_mode="overwrite",
            threads=params.threads,
        )

    def exec_tool(
        self,
        config: MulticomboConfig,
        *,
        code_version: CodeVersion,
        tool: str,
    ) -> RunRef:
        binary = resolve_empiroar_bin(empiroar_defaults_bin=get_settings().empiroar.bin)
        before = run_ids_in_metadata_dir(
            config.output, run_prefix=_MULTICOMBO_RUN_PREFIX
        )
        completed = subprocess.run(  # noqa: S603 - argv built from a typed config
            argv(binary, config), check=False, capture_output=True, text=True
        )
        stderr = multicombo_stderr_path(config.output)
        stderr.parent.mkdir(parents=True, exist_ok=True)
        stderr.write_text(completed.stderr, encoding="utf-8")
        if completed.returncode != 0:
            raise RuntimeError(
                f"empiroar experimental multicombo failed "
                f"(exit {completed.returncode}): {completed.stderr}"
            )
        return RunRef(
            run_id=run_id_added_since(
                config.output,
                run_prefix=_MULTICOMBO_RUN_PREFIX,
                tool=tool,
                before=before,
            ),
            output_path=config.output,
            code_version=code_version,
            tool=tool,
        )

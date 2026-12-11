"""Provider targets for declarative provider-resolution tests.

Every attribute here exists to be named as a ``module:attribute`` reference in
``providers.*`` settings. The call recorders make it observable how many times
the framework invoked a provider factory during a single definitions build --
the property that regressed when ``build_definitions`` resolved one container
and ``build_testkit_runtime`` silently resolved another.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import cast

from empiroar.core import GwasConfig

from sample_strategies import (
    ConvertInvocationStrategy,
    GwasInvocationStrategy,
    WgrInvocationStrategy,
)
from empiroar.testkit.core.checks.base import CheckContext, CheckModel
from empiroar.testkit.core.invokers import BuildContext, ensure_ending_slash
from empiroar.testkit.core.primitives import OutputSpec, TestCase, ToolExecution
from empiroar.testkit.core.readers import ReaderFactory
from empiroar.testkit.core.value_objects import CheckResult
from empiroar.testkit.provider import TestkitDefinitions

CASE_FACTORY_CALLS: list[str] = []
READER_FACTORY_CALLS: list[str] = []
CONFIG_BUILDER_CALLS: list[str] = []

SAMPLE_OUTPUT_TYPE = "sample_provider_output"


def reset_provider_calls() -> None:
    """Clear the call recorders so a test can count from zero."""
    CASE_FACTORY_CALLS.clear()
    READER_FACTORY_CALLS.clear()
    CONFIG_BUILDER_CALLS.clear()


def counting_case() -> TestCase:
    """Minimal single-tool case that records every factory invocation."""
    CASE_FACTORY_CALLS.append("counting_case")
    return TestCase(
        name="counting_case",
        datasets={},
        tool_executions=(
            ToolExecution(
                tool="wgr",
                inputs={},
                emits=(OutputSpec("loco_offsets", "loco_offsets"),),
            ),
        ),
    )


@dataclass(frozen=True, slots=True)
class SampleOutputReader:
    """Structural :class:`OutputReader` for a provider-supplied output type."""

    output_path: str
    metadata: None = None


def sample_output_reader(path: str) -> SampleOutputReader:
    READER_FACTORY_CALLS.append(path)
    return SampleOutputReader(output_path=path)


def not_a_reader(path: str) -> int:
    """Callable with the reader signature that returns a non-reader object."""
    return len(path)


def counting_gwas_config_builder(
    ctx: BuildContext,
    params: object,
) -> Iterable[GwasConfig]:
    del params
    CONFIG_BUILDER_CALLS.append(ctx.out_dir)
    yield GwasConfig(
        ctx.upstream_path("roar"),
        ctx.upstream_path("phenotype"),
        ensure_ending_slash(ctx.out_dir),
        phenotypes=["sample"],
    )


class RequiredParamCheck(CheckModel):
    """Check whose required field is only supplied by YAML ``params``.

    Constructing this class with zero arguments raises a pydantic
    ``ValidationError``, so provider resolution must type-check the class
    without instantiating it.
    """

    min_rows: int
    output_key: str = "loco_offsets"
    name: str = "required_param_check"

    def applies_to(self, output_type: str) -> bool:
        del output_type
        return True

    def evaluate(self, ctx: CheckContext) -> CheckResult:
        del ctx
        return CheckResult.success(details={"min_rows": self.min_rows})


@dataclass(frozen=True, slots=True)
class NotAStrategy:
    """Class that is not an ``InvocationStrategy`` (no ``spec``/``tool_name``)."""

    label: str = field(default="not-a-strategy")


# ``SampleOutputReader`` is a frozen dataclass and ``OutputReader`` declares
# writable attributes, so a type checker rejects the factory's return type even
# though the runtime isinstance check the wrapper performs passes.
_SAMPLE_READER = cast(ReaderFactory, sample_output_reader)

# Relative to *this module's* directory, which is what a bundle's case_files
# resolve against.
BUNDLE_CASE_FILE = "sample_case_files/bundle_case.yaml"


def bundle_case() -> TestCase:
    """Minimal single-tool case contributed through a bundle.

    Deliberately not ``counting_case``: a module-level bundle instance is needed
    for the instance-form ref, and building one at import time must not append to
    the call recorders other tests count.
    """
    return TestCase(
        name="bundle_case",
        datasets={},
        tool_executions=(
            ToolExecution(
                tool="wgr",
                inputs={},
                emits=(OutputSpec("loco_offsets", "loco_offsets"),),
            ),
        ),
    )


def bundle_definitions() -> TestkitDefinitions:
    """Bundle contributing all six kinds, in the callable ref form."""
    return TestkitDefinitions(
        cases=[bundle_case()],
        case_files=[BUNDLE_CASE_FILE],
        strategies=[
            ConvertInvocationStrategy,
            WgrInvocationStrategy,
            GwasInvocationStrategy,
        ],
        checks=[RequiredParamCheck],
        gwas_config_builders={"bundle_pipeline": counting_gwas_config_builder},
        readers={SAMPLE_OUTPUT_TYPE: _SAMPLE_READER},
    )


# Instance-form ref target. Constructing a bundle is inert, so a module-level
# instance is safe; the callable form exists so a *provider module* need not do
# any work at import.
BUNDLE_DEFINITIONS = bundle_definitions()


def required_param_check_definitions() -> TestkitDefinitions:
    """Bundle whose only contribution is the ``RequiredParamCheck`` name."""
    return TestkitDefinitions(checks=[RequiredParamCheck])


def aliased_required_param_check_definitions() -> TestkitDefinitions:
    """Second bundle claiming the same check name through the mapping form."""
    return TestkitDefinitions(checks={"RequiredParamCheck": RequiredParamCheck})


def convert_strategy_definitions() -> TestkitDefinitions:
    """Bundle claiming only the ``('convert', 'sample')`` strategy key."""
    return TestkitDefinitions(strategies=[ConvertInvocationStrategy])


def builtin_shadowing_definitions() -> TestkitDefinitions:
    """Bundle that takes over a built-in check name and reader output type."""
    return TestkitDefinitions(
        checks={"PerfVsBaseline": RequiredParamCheck},
        readers={"loco_offsets": _SAMPLE_READER},
    )

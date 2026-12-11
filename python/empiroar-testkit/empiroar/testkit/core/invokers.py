"""Tool invocation protocol and empiroar strategies (no Dagster dependency)."""

from __future__ import annotations

import subprocess
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import (
    Any,
    ClassVar,
    Generic,
    Literal,
    Protocol,
    TYPE_CHECKING,
    TypeVar,
    cast,
    runtime_checkable,
)

from empiroar.core import (
    ConvertConfig,
    GwasConfig,
    LdClumpConfig,
    LdConfig,
    MetaConfig,
    MrConfig,
    PhenoAssocConfig,
    VariantFilterConfig,
    WgrConfig,
)

from empiroar.testkit.core.cli_argv import (
    argv,
    convert_run_id_from_output,
    gwas_run_id_added_since,
    gwas_run_ids_in_output,
    ld_clump_run_id_added_since,
    ld_clump_run_ids_in_output,
    ld_run_id_from_output,
    resolve_empiroar_bin,
    wgr_run_id_added_since,
    wgr_run_ids_in_output,
)
from empiroar.testkit.core.invocation import (
    RunRef,
    invoke_convert_pyo3,
    invoke_gwas_pyo3,
    invoke_ld_clump_pyo3,
    invoke_ld_pyo3,
    invoke_meta_pyo3,
    invoke_mr_pyo3,
    invoke_pheno_assoc_pyo3,
    invoke_wgr_pyo3,
)
from empiroar.testkit.core.logs import get_logger
from empiroar.testkit.core.paths import to_upath
from empiroar.testkit.core.primitives import (
    OutputSpec,
    ToolExecution,
    is_input_dataset_ref,
    is_output_ref,
)
from empiroar.testkit.core.value_objects import CodeVersion

if TYPE_CHECKING:
    from empiroar.testkit.core.config_builders import ConfigBuilderRegistry

InvocationMechanism = Literal["pyo3", "cli"]
PROCESS_THREAD_BUDGET_METADATA_KEY = "empiroar_process_thread_budget"


@runtime_checkable
class EmpiroarDefaults(Protocol):
    """Invocation and provenance defaults supplied by the settings layer."""

    bin: str | None = None
    mechanism: InvocationMechanism = "pyo3"
    build_profile: str = "dev"
    commit: str = ""
    version: str = ""
    feature_flags: str = ""
    target: str = ""


ConfigT = TypeVar("ConfigT")


@dataclass(frozen=True, slots=True)
class NoParams:
    """Empty params schema for strategies with no per-case knobs."""


def params_as_dict(params: Any) -> dict[str, Any]:
    """Serialize a strategy params object to a plain dict for ``ToolExecution.config``."""
    model_dump = getattr(params, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        if isinstance(dumped, dict):
            return dumped
        msg = f"params model_dump() returned {type(dumped).__name__}, expected dict"
        raise TypeError(msg)
    return asdict(params)


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Static metadata for an :class:`InvocationStrategy`.

    Declares the default shape of ``ToolExecution`` rows the strategy
    materializes and the case-level constraints validated by
    :meth:`~empiroar.testkit.core.primitives.TestCase.from_strategies`.

    Attributes:
        tool: Empiroar subcommand identity (for example ``"convert"``,
            ``"wgr"``, ``"gwas"``). Combined with ``variant`` as the registry
            key for :class:`~empiroar.testkit.core.strategy_registry.InvocationStrategyRegistry`.
        variant: Strategy name stored on each execution as
            :attr:`~empiroar.testkit.core.primitives.ToolExecution.strategy`
            and used with ``tool`` when registering or resolving a strategy.
        inputs: Default input wiring for ``ToolExecution.inputs``. Values use
            ``$slot`` for dataset bindings and ``@emit`` for upstream tool
            outputs.
        emits: Named outputs this tool produces. Downstream tools and checks
            reference these names via ``@`` refs.
        reads_axes: Grid axis names whose values this tool consumes from
            ``config["axis_values"]``. Each grid axis targeting this tool must
            appear here, or in the resolved GWAS config builder metadata.
        params_type: Dataclass type for per-case knobs under
            ``config["params"]``. Defaults to :class:`NoParams` when the
            strategy exposes no configurable parameters.
    """

    tool: str
    variant: str
    inputs: Mapping[str, str]
    emits: tuple[OutputSpec, ...]
    reads_axes: frozenset[str]
    params_type: type = NoParams


def _resource_profile_timeseries_path(out_dir: str) -> str:
    return str(to_upath(out_dir) / "resource_profile_timeseries.parquet")


def axis_values_from_config(config: Mapping[str, object] | object) -> dict[str, str]:
    """Extract the grid ``axis_values`` the component injects on a ``ToolExecution``."""
    if not isinstance(config, Mapping):
        msg = "axis_values requires ToolExecution.config to be a mapping"
        raise TypeError(msg)
    axis_values = config.get("axis_values", {})
    if not isinstance(axis_values, Mapping):
        msg = "axis_values must be a mapping on ToolExecution.config"
        raise TypeError(msg)
    return {str(key): str(value) for key, value in axis_values.items()}


@dataclass(frozen=True, slots=True)
class BuildContext:
    """Execution context handed to ``build_configs``.

    Centralizes the extraction every strategy otherwise repeats: grid axis
    values, the resource-profile timeseries path, and upstream-output path
    lookup. Strategies receive this instead of the raw ``(exe, out_dir,
    code_version)`` triple so the plumbing is read once, in one place.

    ``config_builders`` carries the build-scoped GWAS config-builder registry so
    ``build_configs`` implementations can resolve named builders without reading
    a process-global registry.
    """

    exe: ToolExecution
    out_dir: str
    code_version: CodeVersion
    config_builders: ConfigBuilderRegistry | None = None

    @property
    def inputs(self) -> Mapping[str, str]:
        return self.exe.inputs

    @property
    def axis_values(self) -> dict[str, str]:
        return axis_values_from_config(self.exe.config)

    @property
    def resource_profile_timeseries(self) -> str:
        return _resource_profile_timeseries_path(self.out_dir)

    def upstream_path(self, slot: str) -> str:
        """Resolved filesystem path for an upstream tool input parameter."""
        if slot not in self.exe.inputs:
            msg = (
                f"upstream input {slot!r} is missing on tool {self.exe.tool!r}; "
                "expected a resolved path after dataset and upstream wiring"
            )
            raise ValueError(msg)
        value = self.exe.inputs[slot]
        if is_input_dataset_ref(value) or is_output_ref(value):
            msg = (
                f"upstream input {slot!r} on tool {self.exe.tool!r} is unresolved: "
                f"{value!r}"
            )
            raise ValueError(msg)
        return value


def _composite_run_ref(
    *,
    refs: Sequence[RunRef],
    out_dir: str,
    code_version: CodeVersion,
    tool: str,
) -> RunRef:
    """Collapse an asset's sub-calls into the one ref the asset returns.

    ``run_id`` stays the last sub-call's, which is the id downstream code has
    always used to name a run. ``sub_run_ids`` keeps all of them so metrics are
    computed from the calls the asset actually made: taking the last call alone
    under-reports a summed duration by roughly the call count, and which call is
    last depends on nothing more principled than population iteration order.
    """
    return RunRef(
        run_id=refs[-1].run_id,
        output_path=out_dir,
        code_version=code_version,
        tool=tool,
        sub_run_ids=tuple(run_id for ref in refs for run_id in ref.tool_run_ids),
    )


@runtime_checkable
class ToolInvoker(Protocol):
    def invoke(self, exe: ToolExecution, out_dir: str) -> RunRef: ...


@runtime_checkable
class InvocationStrategyProtocol(Protocol):
    spec: ClassVar[ToolSpec]

    def invoke(
        self,
        exe: ToolExecution,
        out_dir: str,
        code_version: CodeVersion,
    ) -> RunRef: ...


class InvocationStrategy(ABC, Generic[ConfigT]):
    """Template-method base: ``build_configs`` → ``exec_tool`` → ``compose_ref``."""

    spec: ClassVar[ToolSpec]

    @classmethod
    def tool_name(cls) -> str:
        """Empiroar subcommand identity (``spec.tool``)."""
        return cls.spec.tool

    @abstractmethod
    def build_configs(self, ctx: BuildContext) -> Iterable[ConfigT]:
        """Materialize one or more typed configs from the execution context.

        Implementations must be side-effect-free: ``invoke`` runs each config in
        order, so no sub-run may depend on another sub-run's output.
        """

    @abstractmethod
    def exec_tool(
        self,
        config: ConfigT,
        *,
        code_version: CodeVersion,
        tool: str,
    ) -> RunRef: ...

    def compose_ref(self, refs: list[RunRef], *, ctx: BuildContext) -> RunRef:
        """Reduce the sub-call refs to the one the asset returns.

        The default keeps the last call's ``output_path`` -- overriding it is a
        strategy's business -- but still carries every sub-call forward, so a
        multi-config strategy that does not override this does not silently lose
        the calls its metrics have to account for.
        """
        last = refs[-1]
        if len(refs) == 1:
            return last
        return replace(
            last,
            sub_run_ids=tuple(run_id for ref in refs for run_id in ref.tool_run_ids),
        )

    def process_thread_budget(
        self,
        exe: ToolExecution,
        *,
        axis_values: Mapping[str, str],
    ) -> int | None:
        """Describe the Rayon budget this asset will request in its host process.

        Testkit's default executor gives each asset its own process, but
        ``--in-process`` deliberately puts every native invocation behind one
        process-global Rayon pool. Publishing the budget before materialization
        lets the CLI reject incompatible assets by name instead of failing on a
        later native call after earlier assets have already produced outputs.

        Strategies whose budget is derived from axes or another builder should
        override this method. The default covers the ordinary ``params.threads``
        convention and leaves an unset budget unknown rather than guessing the
        host's resolver default.

        Args:
            exe: Tool execution template whose parameters configure the asset.
            axis_values: Expanded grid-axis values for this asset.

        Returns:
            The positive process thread budget when statically known, otherwise
            ``None``.
        """
        del axis_values
        params = self.params_from(exe)
        threads = getattr(params, "threads", None)
        return int(threads) if threads is not None else None

    def invoke(
        self,
        exe: ToolExecution,
        out_dir: str,
        code_version: CodeVersion,
        config_builders: ConfigBuilderRegistry | None = None,
    ) -> RunRef:
        logger = get_logger(__name__)
        ctx = BuildContext(
            exe=exe,
            out_dir=out_dir,
            code_version=code_version,
            config_builders=config_builders,
        )
        refs: list[RunRef] = []
        for i, config in enumerate(self.build_configs(ctx)):
            start = time.time()
            refs.append(
                self.exec_tool(config, code_version=code_version, tool=exe.tool)
            )
            end = time.time()
            logger.debug(
                f"Execution time for config {exe.tool}({i}): {end - start} seconds"
            )
        if not refs:
            msg = f"{type(self).__name__} produced no configs"
            raise ValueError(msg)
        return self.compose_ref(refs, ctx=ctx)

    def _resolved_defaults(self) -> Any:
        return getattr(self, "tool_defaults", None) or self.spec.params_type()

    def _resolved_emits(self) -> tuple[OutputSpec, ...]:
        return getattr(self, "tool_emits", None) or self.spec.emits

    def _resolved_inputs(self) -> Mapping[str, str]:
        return getattr(self, "tool_inputs", None) or self.spec.inputs

    def _execution_label(self) -> str | None:
        return getattr(self, "execution_label", None)

    def params_from(self, exe: ToolExecution) -> Any:
        raw = exe.config.get("params", {})
        if not isinstance(raw, Mapping):
            msg = (
                f"{type(self).__name__} expected mapping at config['params'], "
                f"got {type(raw).__name__}"
            )
            raise TypeError(msg)
        merged = {**params_as_dict(self._resolved_defaults()), **dict(raw)}
        return self.spec.params_type(**merged)

    def as_tool_execution(
        self,
        *,
        inputs: Mapping[str, str] | None = None,
        emits: tuple[OutputSpec, ...] | None = None,
        params: Mapping[str, Any] | None = None,
        execution_label: str | None = None,
        config_extra: Mapping[str, Any] | None = None,
    ) -> ToolExecution:
        spec = self.spec
        resolved_inputs = (
            dict(inputs) if inputs is not None else dict(self._resolved_inputs())
        )
        resolved_emits = emits if emits is not None else self._resolved_emits()
        # if not resolved_inputs:
        #     msg = (
        #         f"{type(self).__name__}.as_tool_execution() requires explicit inputs=; "
        #         "this strategy has no default input wiring"
        #     )
        #     raise ValueError(msg)
        if not resolved_emits:
            msg = (
                f"{type(self).__name__}.as_tool_execution() requires explicit emits=; "
                "this strategy has no default emit declarations"
            )
            raise ValueError(msg)

        defaults_dict = params_as_dict(self._resolved_defaults())
        merged_params = (
            {**defaults_dict, **dict(params)} if params is not None else defaults_dict
        )
        resolved_label = (
            execution_label if execution_label is not None else self._execution_label()
        )
        config: dict[str, Any] = {"params": merged_params}
        if resolved_label is not None:
            config["execution_label"] = resolved_label
        config_builder = getattr(self, "config_builder", None)
        if config_builder is not None:
            config["config_builder"] = config_builder
        if config_extra:
            config.update(config_extra)
        return ToolExecution(
            tool=spec.tool,
            inputs=resolved_inputs,
            emits=resolved_emits,
            strategy=spec.variant,
            config=config,
        )


class BaseConvertInvocationStrategy(InvocationStrategy[ConvertConfig]):
    def exec_tool(
        self,
        config: ConvertConfig,
        *,
        code_version: CodeVersion,
        tool: str,
    ) -> RunRef:
        return invoke_convert_pyo3(config, code_version=code_version, tool=tool)


class BaseWgrInvocationStrategy(InvocationStrategy[WgrConfig]):
    def exec_tool(
        self,
        config: WgrConfig,
        *,
        code_version: CodeVersion,
        tool: str,
    ) -> RunRef:
        return invoke_wgr_pyo3(config, code_version=code_version, tool=tool)


class BaseGwasInvocationStrategy(InvocationStrategy[GwasConfig]):
    def exec_tool(
        self,
        config: GwasConfig,
        *,
        code_version: CodeVersion,
        tool: str,
    ) -> RunRef:
        return invoke_gwas_pyo3(config, code_version=code_version, tool=tool)


class BaseMetaInvocationStrategy(InvocationStrategy[MetaConfig]):
    def exec_tool(
        self,
        config: MetaConfig,
        *,
        code_version: CodeVersion,
        tool: str,
    ) -> RunRef:
        return invoke_meta_pyo3(config, code_version=code_version, tool=tool)


class BaseLdInvocationStrategy(InvocationStrategy[LdConfig]):
    def exec_tool(
        self,
        config: LdConfig,
        *,
        code_version: CodeVersion,
        tool: str,
    ) -> RunRef:
        return invoke_ld_pyo3(config, code_version=code_version, tool=tool)


class BaseLdClumpInvocationStrategy(InvocationStrategy[LdClumpConfig]):
    def exec_tool(
        self,
        config: LdClumpConfig,
        *,
        code_version: CodeVersion,
        tool: str,
    ) -> RunRef:
        return invoke_ld_clump_pyo3(config, code_version=code_version, tool=tool)


class BasePhenoAssocInvocationStrategy(InvocationStrategy[PhenoAssocConfig]):
    def exec_tool(
        self,
        config: PhenoAssocConfig,
        *,
        code_version: CodeVersion,
        tool: str,
    ) -> RunRef:
        return invoke_pheno_assoc_pyo3(config, code_version=code_version, tool=tool)


class BaseMrInvocationStrategy(InvocationStrategy[MrConfig]):
    def exec_tool(
        self,
        config: MrConfig,
        *,
        code_version: CodeVersion,
        tool: str,
    ) -> RunRef:
        return invoke_mr_pyo3(config, code_version=code_version, tool=tool)


@dataclass(frozen=True, slots=True)
class ConvertDefaultInvocationStrategy(BaseConvertInvocationStrategy):
    """Single-shot convert from ``ConvertConfig`` on ``exe.config``."""

    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="convert",
        variant="default",
        inputs={},
        emits=(),
        reads_axes=frozenset(),
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[ConvertConfig]:
        yield convert_config_for_invocation(ctx.exe, ctx.out_dir)


@dataclass(frozen=True, slots=True)
class WgrDefaultInvocationStrategy(BaseWgrInvocationStrategy):
    """Single-shot wgr from ``WgrConfig`` on ``exe.config``."""

    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="wgr",
        variant="default",
        inputs={},
        emits=(),
        reads_axes=frozenset(),
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[WgrConfig]:
        yield wgr_config_for_invocation(ctx.exe, ctx.out_dir)


@dataclass(frozen=True, slots=True)
class GwasDefaultInvocationStrategy(BaseGwasInvocationStrategy):
    """Single-shot gwas from ``GwasConfig`` on ``exe.config``."""

    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="gwas",
        variant="default",
        inputs={},
        emits=(),
        reads_axes=frozenset(),
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[GwasConfig]:
        yield gwas_config_for_invocation(ctx.exe, ctx.out_dir)


@dataclass(frozen=True, slots=True)
class MetaDefaultInvocationStrategy(BaseMetaInvocationStrategy):
    """Single-shot meta replay from ``MetaConfig`` on ``exe.config``."""

    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="meta",
        variant="default",
        inputs={},
        emits=(),
        reads_axes=frozenset(),
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[MetaConfig]:
        yield meta_config_for_invocation(ctx.exe, ctx.out_dir)


@dataclass(frozen=True, slots=True)
class PhenoAssocDefaultInvocationStrategy(BasePhenoAssocInvocationStrategy):
    """Single-shot pheno-assoc from a ``PhenoAssocConfig`` on ``exe.config``."""

    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="pheno-assoc",
        variant="default",
        inputs={},
        emits=(),
        reads_axes=frozenset(),
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[PhenoAssocConfig]:
        yield pheno_assoc_config_for_invocation(ctx.exe, ctx.out_dir)


@dataclass(frozen=True, slots=True)
class EmpiroarInvoker:
    code_version: CodeVersion
    mechanism: InvocationMechanism = "pyo3"
    empiroar_bin: str | None = None
    config_builders: ConfigBuilderRegistry | None = None
    empiroar_defaults: EmpiroarDefaults | None = None

    def invoke(
        self,
        exe: ToolExecution,
        out_dir: str,
        strategy: InvocationStrategy[Any],
        *,
        cli_run_command: Callable[[list[str]], None] | None = None,
    ) -> RunRef:
        if self.mechanism == "pyo3":
            return strategy.invoke(
                exe, out_dir, self.code_version, self.config_builders
            )
        return self._invoke_cli(
            strategy,
            exe,
            out_dir,
            cli_run_command=cli_run_command,
        )

    def _invoke_cli(
        self,
        strategy: InvocationStrategy[Any],
        exe: ToolExecution,
        out_dir: str,
        *,
        cli_run_command: Callable[[list[str]], None] | None = None,
    ) -> RunRef:
        logger = get_logger(__name__)
        ctx = BuildContext(
            exe=exe,
            out_dir=out_dir,
            code_version=self.code_version,
            config_builders=self.config_builders,
        )
        refs: list[RunRef] = []
        for i, config in enumerate(strategy.build_configs(ctx)):
            start = time.time()
            refs.append(
                self._exec_cli_config(
                    config,
                    tool=exe.tool,
                    out_dir=out_dir,
                    cli_run_command=cli_run_command,
                )
            )
            end = time.time()
            logger.debug(
                f"CLI execution time for config {exe.tool}({i}): {end - start} seconds"
            )
        if not refs:
            msg = f"{type(strategy).__name__} produced no configs"
            raise ValueError(msg)
        return strategy.compose_ref(refs, ctx=ctx)

    def _exec_cli_config(
        self,
        config: object,
        *,
        tool: str,
        out_dir: str,
        cli_run_command: Callable[[list[str]], None] | None = None,
    ) -> RunRef:
        if tool == "gwas" and isinstance(config, GwasConfig):
            return self._exec_gwas_cli(
                config,
                out_dir,
                cli_run_command=cli_run_command,
            )
        if tool == "wgr" and isinstance(config, WgrConfig):
            return self._exec_wgr_cli(
                config,
                out_dir,
                cli_run_command=cli_run_command,
            )
        if tool == "convert" and isinstance(config, ConvertConfig):
            return self._exec_convert_cli(
                config,
                cli_run_command=cli_run_command,
            )
        if tool == "ld" and isinstance(config, LdConfig):
            return self._exec_ld_cli(
                config,
                cli_run_command=cli_run_command,
            )
        if tool == "ld-clump" and isinstance(config, LdClumpConfig):
            return self._exec_ld_clump_cli(
                config,
                out_dir,
                cli_run_command=cli_run_command,
            )
        msg = (
            f"cli mechanism does not support {tool!r} with config type "
            f"{type(config).__name__}; use mechanism='pyo3'"
        )
        raise ValueError(msg)

    def _run_cli(
        self,
        command: list[str],
        *,
        tool: str,
        cli_run_command: Callable[[list[str]], None] | None = None,
    ) -> None:
        """Execute one empiroar argv, raising with captured output on failure."""
        if cli_run_command is not None:
            cli_run_command(command)
            return
        completed = subprocess.run(  # noqa: S603 - argv built from typed configs
            command,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"empiroar {tool} CLI failed (exit {completed.returncode}): "
                f"{completed.stderr or completed.stdout}"
            )

    def _exec_convert_cli(
        self,
        config: ConvertConfig,
        *,
        cli_run_command: Callable[[list[str]], None] | None = None,
    ) -> RunRef:
        empiroar_bin = resolve_empiroar_bin(
            self.empiroar_bin,
            empiroar_defaults_bin=(
                self.empiroar_defaults.bin if self.empiroar_defaults else None
            ),
        )
        self._run_cli(
            argv(empiroar_bin, config),
            tool="convert",
            cli_run_command=cli_run_command,
        )
        out_dir = config.output.rstrip("/")
        return RunRef(
            run_id=convert_run_id_from_output(out_dir),
            output_path=out_dir,
            code_version=self.code_version,
            tool="convert",
        )

    def _exec_ld_cli(
        self,
        config: LdConfig,
        *,
        cli_run_command: Callable[[list[str]], None] | None = None,
    ) -> RunRef:
        empiroar_bin = resolve_empiroar_bin(
            self.empiroar_bin,
            empiroar_defaults_bin=(
                self.empiroar_defaults.bin if self.empiroar_defaults else None
            ),
        )
        self._run_cli(
            argv(empiroar_bin, config),
            tool="ld",
            cli_run_command=cli_run_command,
        )
        out_dir = config.output.rstrip("/")
        return RunRef(
            run_id=ld_run_id_from_output(out_dir),
            output_path=out_dir,
            code_version=self.code_version,
            tool="ld",
        )

    def _exec_ld_clump_cli(
        self,
        config: LdClumpConfig,
        out_dir: str,
        *,
        cli_run_command: Callable[[list[str]], None] | None = None,
    ) -> RunRef:
        empiroar_bin = resolve_empiroar_bin(
            self.empiroar_bin,
            empiroar_defaults_bin=(
                self.empiroar_defaults.bin if self.empiroar_defaults else None
            ),
        )
        # Snapshot before invoking: clump calls share one output root, and run
        # ids are random UUIDs, so the diff is the only way to name this call.
        before = ld_clump_run_ids_in_output(out_dir)
        self._run_cli(
            argv(empiroar_bin, config),
            tool="ld-clump",
            cli_run_command=cli_run_command,
        )
        run_id = ld_clump_run_id_added_since(out_dir, before)
        return RunRef(
            run_id=run_id,
            output_path=out_dir,
            code_version=self.code_version,
            tool="ld-clump",
        )

    def _exec_gwas_cli(
        self,
        config: GwasConfig,
        out_dir: str,
        *,
        cli_run_command: Callable[[list[str]], None] | None = None,
    ) -> RunRef:
        empiroar_bin = resolve_empiroar_bin(
            self.empiroar_bin,
            empiroar_defaults_bin=(
                self.empiroar_defaults.bin if self.empiroar_defaults else None
            ),
        )
        before = gwas_run_ids_in_output(out_dir)
        self._run_cli(
            argv(empiroar_bin, config),
            tool="gwas",
            cli_run_command=cli_run_command,
        )
        run_id = gwas_run_id_added_since(out_dir, before)
        return RunRef(
            run_id=run_id,
            output_path=out_dir,
            code_version=self.code_version,
            tool="gwas",
        )

    def _exec_wgr_cli(
        self,
        config: WgrConfig,
        out_dir: str,
        *,
        cli_run_command: Callable[[list[str]], None] | None = None,
    ) -> RunRef:
        empiroar_bin = resolve_empiroar_bin(
            self.empiroar_bin,
            empiroar_defaults_bin=(
                self.empiroar_defaults.bin if self.empiroar_defaults else None
            ),
        )
        # Snapshot before invoking: a multi-call wgr strategy writes one sidecar
        # per population under this same root, and run ids are random UUIDs, so
        # the diff is the only way to name the run this call produced.
        before = wgr_run_ids_in_output(out_dir)
        self._run_cli(
            argv(empiroar_bin, config),
            tool="wgr",
            cli_run_command=cli_run_command,
        )
        run_id = wgr_run_id_added_since(out_dir, before)
        return RunRef(
            run_id=run_id,
            output_path=out_dir,
            code_version=self.code_version,
            tool="wgr",
        )


@dataclass(frozen=True, slots=True)
class CliProcessResult:
    """Outcome of one concurrent empiroar subprocess.

    Tool-agnostic: carries the argv, exit code, and captured output for a single
    process in a concurrent fan-out. The caller decides which non-zero exits are
    expected (for example the losing writer in a same-chromosome collision).
    """

    argv: list[str]
    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


# Backward-compatible alias: the concurrent-convert e2e imports this name.
ConvertProcessResult = CliProcessResult


def _run_argv_concurrently(commands: list[list[str]]) -> list[CliProcessResult]:
    """Launch every argv as its own OS process at once, then join in order.

    Running as separate processes (not threads) is required to exercise the
    cross-process CAS metadata merge and per-chromosome ``.claim`` guard:
    in-process empiroar shares a single global rayon pool and never contends on
    ``metadata.json``. All processes are started before any is awaited so they
    genuinely race; results are returned in input order.
    """
    processes = [
        subprocess.Popen(  # noqa: S603 - argv is built from typed configs, no shell
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for command in commands
    ]
    results: list[CliProcessResult] = []
    for command, process in zip(commands, processes, strict=True):
        stdout, stderr = process.communicate()
        results.append(
            CliProcessResult(
                argv=command,
                returncode=process.returncode,
                stdout=stdout,
                stderr=stderr,
            )
        )
    return results


def run_convert_processes_concurrently(
    configs: Iterable[ConvertConfig],
    *,
    empiroar_bin: str | None = None,
    empiroar_defaults_bin: str | None = None,
) -> list[CliProcessResult]:
    """Launch one ``empiroar convert`` OS process per config, all at once.

    Each config typically shares one ``output_path`` prefix while owning a
    disjoint ``chromosomes`` subset under ``write_mode='append-skip-existing'``,
    exercising the cross-process CAS metadata merge and the per-chromosome
    ``.claim`` guard (see :func:`_run_argv_concurrently`).
    """
    resolved_bin = resolve_empiroar_bin(
        empiroar_bin, empiroar_defaults_bin=empiroar_defaults_bin
    )
    commands = [argv(resolved_bin, config) for config in configs]
    return _run_argv_concurrently(commands)


def run_variant_filter_processes_concurrently(
    configs: Iterable[VariantFilterConfig],
    *,
    empiroar_bin: str | None = None,
    empiroar_defaults_bin: str | None = None,
) -> list[CliProcessResult]:
    """Launch one ``empiroar variant-filter`` OS process per config, all at once.

    ``variant-filter`` has no ``--chromosomes`` subset (fan-out is deferred), so
    concurrent writers to a shared ``output_path`` under
    ``write_mode='append-skip-existing'`` all process the same chromosomes and
    race on the per-chromosome ``.claim`` marker: exactly one writer wins each
    chromosome and any other fails loud before writing a colliding part file.
    Separate OS processes are required for the same rayon-global-pool reason as
    convert (see :func:`_run_argv_concurrently`).
    """
    resolved_bin = resolve_empiroar_bin(
        empiroar_bin, empiroar_defaults_bin=empiroar_defaults_bin
    )
    commands = [argv(resolved_bin, config) for config in configs]
    return _run_argv_concurrently(commands)


def ensure_ending_slash(path: str) -> str:
    """Return a roar dataset root path with a trailing slash."""
    return f"{path.rstrip('/')}/"


_Config = TypeVar(
    "_Config", ConvertConfig, WgrConfig, GwasConfig, MetaConfig, PhenoAssocConfig
)


def _with_output(base: _Config, output: str) -> _Config:
    """Copy ``base`` with ``output`` replaced, keeping which fields were explicit.

    Rebuilds through the config's pickle protocol, so every field travels and
    the occurrence set is restored afterwards. Re-supplying every keyword
    without that step would mark all of them explicit, which changes the
    parameter report and turns each defaulted knob into an inert-parameter
    warning.
    """
    args, kwargs = base.__getnewargs_ex__()
    positional_names = [name for name in base.to_dict() if name not in kwargs]
    positional = dict(zip(positional_names, args, strict=True))
    positional["output"] = output
    # The pickle protocol types every value as `object`; the constructor
    # re-validates them, as it does on unpickling.
    config_type = cast("Callable[..., _Config]", type(base))
    rebuilt = config_type(*positional.values(), **kwargs)
    rebuilt.__setstate__(base.explicit_parameters())
    return rebuilt


def convert_config_for_invocation(exe: ToolExecution, out_dir: str) -> ConvertConfig:
    raw_config = exe.get_config_value("convert_config")
    if not isinstance(raw_config, ConvertConfig):
        raise TypeError(
            "convert ToolExecution.config must include a ConvertConfig at key "
            f"'convert_config', got {type(raw_config).__name__}"
        )
    return _with_output(raw_config, ensure_ending_slash(out_dir))


def wgr_config_for_invocation(exe: ToolExecution, out_dir: str) -> WgrConfig:
    raw_config = exe.get_config_value("wgr_config")
    if not isinstance(raw_config, WgrConfig):
        raise TypeError(
            "wgr ToolExecution.config must include a WgrConfig at key 'wgr_config', "
            f"got {type(raw_config).__name__}"
        )
    return _with_output(raw_config, out_dir)


def gwas_config_for_invocation(exe: ToolExecution, out_dir: str) -> GwasConfig:
    config = exe.config
    if isinstance(config, GwasConfig):
        raw_config = config
    elif isinstance(config, Mapping):
        candidate = config.get("gwas_config", config)
        if not isinstance(candidate, GwasConfig):
            raise TypeError(
                "gwas ToolExecution.config must include a GwasConfig at key 'gwas_config', "
                f"got {type(candidate).__name__}"
            )
        raw_config = candidate
    else:
        raise TypeError(
            "gwas ToolExecution.config must be a GwasConfig or mapping with 'gwas_config', "
            f"got {type(config).__name__}"
        )
    return _with_output(raw_config, out_dir)


def meta_config_for_invocation(exe: ToolExecution, out_dir: str) -> MetaConfig:
    raw_config = exe.get_config_value("meta_config")
    if not isinstance(raw_config, MetaConfig):
        raise TypeError(
            "meta ToolExecution.config must include a MetaConfig at key "
            f"'meta_config', got {type(raw_config).__name__}"
        )
    return _with_output(raw_config, out_dir)


def pheno_assoc_config_for_invocation(
    exe: ToolExecution, out_dir: str
) -> PhenoAssocConfig:
    raw_config = exe.get_config_value("pheno_assoc_config")
    if not isinstance(raw_config, PhenoAssocConfig):
        raise TypeError(
            "pheno-assoc ToolExecution.config must include a PhenoAssocConfig at key "
            f"'pheno_assoc_config', got {type(raw_config).__name__}"
        )
    return _with_output(raw_config, ensure_ending_slash(out_dir))


def code_version_from_settings(
    *,
    mechanism: InvocationMechanism = "pyo3",
    empiroar_bin: str | None = None,
    commit: str = "",
    tool_version: str = "",
    build_profile: str | None = None,
    feature_flags: str | None = None,
    target_arch: str | None = None,
    empiroar_defaults: EmpiroarDefaults | None = None,
) -> CodeVersion:
    resolved_bin = empiroar_bin or (
        empiroar_defaults.bin if empiroar_defaults is not None else ""
    )
    if mechanism == "cli":
        invocation = f"cli:{resolved_bin}" if resolved_bin else "cli"
    else:
        invocation = "pyo3"
    return CodeVersion(
        commit=commit or (empiroar_defaults.commit if empiroar_defaults else ""),
        tool_version=tool_version
        or (empiroar_defaults.version if empiroar_defaults else ""),
        build_profile=build_profile
        or (empiroar_defaults.build_profile if empiroar_defaults else "dev"),
        feature_flags=feature_flags
        or (empiroar_defaults.feature_flags if empiroar_defaults else ""),
        target_arch=target_arch
        or (empiroar_defaults.target if empiroar_defaults else ""),
        invocation_mechanism=invocation,
    )

"""Dagster resources delegating to core tool invokers and dataset resolution."""

from __future__ import annotations

import shlex
import subprocess
from collections import deque
from collections.abc import Mapping
from typing import Any, TypedDict, Unpack

import dagster as dg
from dagster import AssetExecutionContext, OpExecutionContext
from pydantic import Field

from empiroar.testkit.core.catalog_registry import DatasetCatalogRegistry
from empiroar.testkit.core.config_builders import ConfigBuilderRegistry
from empiroar.testkit.core.datasets import (
    DatasetCatalogEntry,
    DatasetKind,
    DatasetRegistry,
    DatasetSourceMode,
    ResolvedDataset,
)
from empiroar.testkit.core.invocation import RunRef
from empiroar.testkit.core.invokers import (
    EmpiroarInvoker,
    InvocationMechanism,
    InvocationStrategy,
    code_version_from_settings,
)
from empiroar.testkit.core.paths import to_upath
from empiroar.testkit.core.primitives import DatasetRef, ToolExecution
from empiroar.testkit.core.value_objects import CodeVersion
from empiroar.testkit.settings import (
    EmpiroarSettings,
    ReferenceSettings,
    TestkitSettings,
    get_settings,
    project_root,
)

ExecutionContext = AssetExecutionContext | OpExecutionContext


class EmpiroarToolResourceInit(TypedDict):
    mechanism: InvocationMechanism
    empiroar_bin: str | None
    commit: str
    tool_version: str
    build_profile: str
    feature_flags: str
    target_arch: str


class EmpiroarToolResourceOverrides(TypedDict, total=False):
    mechanism: InvocationMechanism
    empiroar_bin: str | None
    commit: str
    tool_version: str
    build_profile: str
    feature_flags: str
    target_arch: str


class DatasetRegistryResourceInit(TypedDict, total=False):
    catalog: list[DatasetEntryConfig]
    local_overrides: dict[str, str]
    repo_root: str | None
    cache_root: str | None
    force_download: bool
    gcs_bearer_token: str | None


class DatasetRegistryResourceOverrides(TypedDict, total=False):
    catalog: list[DatasetEntryConfig]
    local_overrides: dict[str, str]
    repo_root: str | None
    cache_root: str | None
    force_download: bool
    gcs_bearer_token: str | None


def empiroar_tool_from_settings(
    settings: TestkitSettings | None = None,
    **overrides: Unpack[EmpiroarToolResourceOverrides],
) -> EmpiroarToolResource:
    """Build :class:`EmpiroarToolResource` with settings-backed defaults."""
    resolved = settings or get_settings()
    defaults = resolved.empiroar
    payload: EmpiroarToolResourceInit = {
        "mechanism": defaults.mechanism,
        "empiroar_bin": defaults.bin,
        "commit": defaults.commit,
        "tool_version": defaults.version,
        "build_profile": defaults.build_profile,
        "feature_flags": defaults.feature_flags,
        "target_arch": defaults.target,
    }
    if overrides:
        payload = {**payload, **overrides}
    return EmpiroarToolResource(**payload)


def dataset_registry_from_settings(
    settings: TestkitSettings | None = None,
    **overrides: Unpack[DatasetRegistryResourceOverrides],
) -> DatasetRegistryResource:
    """Build :class:`DatasetRegistryResource` with settings-backed defaults."""
    resolved = settings or get_settings()
    payload: DatasetRegistryResourceInit = {
        "repo_root": str(project_root()),
        "cache_root": str(resolved.paths.reference_cache_dir),
        "force_download": resolved.reference.force_download,
        "gcs_bearer_token": resolved.reference.gcs_bearer_token,
    }
    if overrides:
        payload = {**payload, **overrides}
    return DatasetRegistryResource(**payload)


#: Trailing CLI output lines kept to quote back in the failure message.
_CLI_FAILURE_TAIL_LINES = 40


def stream_cli_command(
    command: list[str],
    *,
    tool: str,
    context: ExecutionContext,
) -> None:
    """Run one empiroar argv, forwarding its output into the Dagster event log.

    Deliberately a plain subprocess rather than ``PipesSubprocessClient``: the
    empiroar CLI does not speak the Dagster Pipes protocol, so the client
    contributed nothing but log forwarding, while ``open_pipes_session`` flipped
    ``requires_typed_event_stream`` on the asset context. That flag makes Dagster
    demand the compute function emit ``Output``/``MaterializeResult`` objects, so
    the plain ``OutputHandle`` every tool asset returns was rejected with
    ``DagsterInvariantViolationError`` -- every CLI-mechanism materialization
    failed before the check assets ever ran.

    Args:
        command: Fully built empiroar argv.
        tool: Tool name, used in log lines and the failure message.
        context: Dagster asset or op context whose logger receives the output.

    Raises:
        RuntimeError: The subprocess exited with a non-zero status.
    """
    context.log.debug(f"Running CLI command for {tool}: {shlex.join(command)}")
    tail: deque[str] = deque(maxlen=_CLI_FAILURE_TAIL_LINES)
    # stderr is folded into stdout so interleaved tool logs keep their order.
    process = subprocess.Popen(  # noqa: S603 - argv built from typed configs
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None  # noqa: S101 - guaranteed by stdout=PIPE
    with process.stdout as stream:
        for raw_line in stream:
            line = raw_line.rstrip()
            tail.append(line)
            context.log.info(f"[empiroar {tool}] {line}")
    returncode = process.wait()
    if returncode != 0:
        quoted = "\n".join(tail)
        raise RuntimeError(
            f"empiroar {tool} CLI failed (exit {returncode}): {quoted}"
            if quoted
            else f"empiroar {tool} CLI failed (exit {returncode}) with no output"
        )


class EmpiroarToolResource(dg.ConfigurableResource):
    """Dagster resource that runs empiroar tools from asset and check compute functions.

    Delegates to :class:`~empiroar.testkit.core.invokers.EmpiroarInvoker`, which
    executes a fully resolved :class:`~empiroar.testkit.core.invokers.InvocationStrategy`
    supplied by the caller. Tool assets in
    :mod:`~empiroar.testkit.dagster.component` resolve the strategy once at
    build time (via ``plugins.strategies.resolve``) and pass it to :meth:`run`
    for each materialization; ``ToolExecution.strategy`` is provenance metadata
    only and is not used as a registry lookup key at execution time.

    Two invocation mechanisms are supported:

    * ``pyo3`` (default): in-process calls via Python bindings.
    * ``cli``: subprocess execution. When a Dagster execution ``context`` is provided,
      output is streamed into the Dagster event log by :func:`stream_cli_command`;
      otherwise a local ``subprocess.run`` is used (tests and direct calls).

    Resource fields and :class:`~empiroar.testkit.settings.TestkitSettings` populate the
    :class:`~empiroar.testkit.core.value_objects.CodeVersion` stamped on each
    :class:`~empiroar.testkit.core.invocation.RunRef` and materialization metadata.
    """

    mechanism: InvocationMechanism = Field(
        default="pyo3",
        description=(
            "How empiroar is invoked: ``pyo3`` for in-process bindings or ``cli`` "
            "for a subprocess (requires ``empiroar_bin`` or settings ``empiroar.bin``)."
        ),
    )
    empiroar_bin: str | None = Field(
        default=None,
        description=(
            "Filesystem path to the empiroar CLI binary. Required for ``cli`` when "
            "settings ``empiroar.bin`` is unset."
        ),
    )
    commit: str = Field(
        default="",
        description=(
            "Git commit recorded on materialized outputs. Falls back to settings "
            "``empiroar.commit`` when empty."
        ),
    )
    tool_version: str = Field(
        default="",
        description=(
            "Empiroar version string for provenance. Falls back to settings "
            "``empiroar.version`` when empty."
        ),
    )
    build_profile: str = Field(
        default="",
        description=(
            "Build profile (for example ``dev`` or ``release``) for perf tiers and "
            "baselines. Falls back to settings ``empiroar.build_profile``."
        ),
    )
    feature_flags: str = Field(
        default="",
        description=(
            "Comma-separated feature flags (for example ``mkl``). Falls back to "
            "settings ``empiroar.feature_flags`` when empty."
        ),
    )
    target_arch: str = Field(
        default="",
        description=(
            "Target architecture label for provenance. Falls back to settings "
            "``empiroar.target`` when empty."
        ),
    )

    def _empiroar_defaults(self) -> EmpiroarSettings:
        return EmpiroarSettings(
            bin=self.empiroar_bin,
            mechanism=self.mechanism,
            commit=self.commit,
            version=self.tool_version,
            build_profile=self.build_profile,
            feature_flags=self.feature_flags,
            target=self.target_arch,
        )

    def code_version(self) -> CodeVersion:
        """Build the :class:`~empiroar.testkit.core.value_objects.CodeVersion` for this resource.

        Merges explicit field values with the resource's configured defaults and
        records the configured :attr:`mechanism` as ``invocation_mechanism``.

        Returns:
            Code version metadata attached to tool runs and output handles.
        """
        return code_version_from_settings(
            mechanism=self.mechanism,
            empiroar_bin=self.empiroar_bin,
            commit=self.commit,
            tool_version=self.tool_version,
            build_profile=self.build_profile or None,
            feature_flags=self.feature_flags or None,
            target_arch=self.target_arch or None,
            empiroar_defaults=self._empiroar_defaults(),
        )

    def _invoker(
        self,
        config_builders: ConfigBuilderRegistry | None = None,
    ) -> EmpiroarInvoker:
        return EmpiroarInvoker(
            code_version=self.code_version(),
            mechanism=self.mechanism,
            empiroar_bin=self.empiroar_bin,
            config_builders=config_builders,
            empiroar_defaults=self._empiroar_defaults(),
        )

    def run(
        self,
        exe: ToolExecution,
        out_dir: str,
        strategy: InvocationStrategy,
        context: ExecutionContext | None = None,
        config_builders: ConfigBuilderRegistry | None = None,
    ) -> RunRef:
        """Execute a :class:`~empiroar.testkit.core.primitives.ToolExecution` and return run metadata.

        Executes ``strategy`` against ``exe``, writes tool output under
        ``out_dir``, and returns a :class:`~empiroar.testkit.core.invocation.RunRef`
        with the run id, output path, and :meth:`code_version` provenance. The
        strategy is resolved once at build time (via
        ``plugins.strategies.resolve``) and passed in by the caller;
        ``exe.strategy`` is provenance metadata only.

        When :attr:`mechanism` is ``cli`` and ``context`` is a Dagster asset or op
        context, the subprocess output is streamed line by line into the Dagster
        event log as it is produced.

        Args:
            exe: Fully resolved tool execution (inputs are filesystem paths).
            out_dir: Directory where the strategy writes its root output.
            strategy: Resolved invocation strategy for ``(exe.tool, exe.strategy)``.
            context: Optional Dagster execution context to stream CLI logs into.

        Returns:
            Run reference including output path, run id, tool name, and code version.

        Raises:
            CliInvocationNotConfiguredError: CLI mechanism without ``empiroar_bin`` or
                ``EMPIROAR_BIN``.
            ValueError: Unsupported CLI tool/config combination or strategy produced
                no configs.
            RuntimeError: CLI subprocess exited with a non-zero status.
        """
        if self.mechanism == "cli" and context is not None:

            def run_command(command: list[str]) -> None:
                stream_cli_command(command, tool=exe.tool, context=context)

            return self._invoker(config_builders).invoke(
                exe,
                out_dir,
                strategy,
                cli_run_command=run_command,
            )
        return self._invoker(config_builders).invoke(exe, out_dir, strategy)


class DatasetEntryConfig(dg.Config):
    """Serializable catalog row for one exact dataset alias and version."""

    alias: str = Field(description="Dataset alias used by DatasetRef values.")

    source: str = Field(
        description=(
            "Fully-qualified dataset location: an ``s3://`` / ``gs://`` URI for a "
            "remote dataset, or a local (absolute or repo-relative) path used in place."
        ),
    )
    version: str = Field(
        default="v1",
        description=(
            "Default version for this dataset id (for example ``v3``). Used when a "
            "``DatasetRef`` omits an explicit version and composed into the local "
            "cache path for remote sources."
        ),
    )
    kind: DatasetKind = Field(
        default="file",
        description=(
            "How a remote source is materialized: ``file`` (single object), "
            "``directory`` (a prefix of many objects, for example a ``.roar`` or "
            "``.parquet`` dataset), or ``archive`` (a ``.tar.gz`` extracted after "
            "download)."
        ),
    )
    source_mode: DatasetSourceMode = Field(
        default="explicit",
        description=(
            "Whether source names an exact payload or a convention prefix requiring "
            "payload discovery."
        ),
    )


def catalog_config_from_entries(
    entries: Mapping[Any, DatasetCatalogEntry],
) -> list[DatasetEntryConfig]:
    """Convert core catalog entries to Dagster-serializable config objects.

    Used when wiring the builtin catalog into :class:`DatasetRegistryResource` at
    runtime (for example in :func:`~empiroar.testkit.dagster.runtime_config.build_testkit_runtime`).

    Args:
        entries: Mapping whose values are exact catalog entries.

    Returns:
        Lossless rows suitable for the resource ``catalog`` field.
    """
    return [
        DatasetEntryConfig(
            alias=entry.alias,
            source=entry.source,
            version=entry.version,
            kind=entry.kind,
            source_mode=entry.source_mode,
        )
        for entry in entries.values()
    ]


class DatasetRegistryResource(dg.ConfigurableResource):
    """Dagster resource that resolves dataset refs to local paths for tool assets.

    Wraps :class:`~empiroar.testkit.core.datasets.DatasetRegistry` so case dataset
    slots and ``$``-prefixed tool inputs can be turned into filesystem paths at
    materialization time. Tool assets in
    :mod:`~empiroar.testkit.dagster.component` call :meth:`annotate_tool_execution`
    after upstream outputs are wired and before :class:`EmpiroarToolResource` runs.

    Resolution for each :class:`~empiroar.testkit.core.primitives.DatasetRef`
    proceeds in order:

    1. **Catalog lookup** — the ref selects a :attr:`catalog` row by
       ``(alias, version)``; unversioned refs require a sole registered version.
       An unknown alias, or an ambiguous unversioned ref, fails here.
    2. **Local override** — :attr:`local_overrides`, keyed by ``alias`` or
       ``alias@version``.
    3. **Env var** — ``TESTKIT_DATASETS__<ALIAS>``, when set and non-blank.
    4. **Entry source** — the row's ``source``: a remote URI is materialized into
       :attr:`cache_root` per its ``kind``, while a local path is used in place
       (relative paths resolve against :attr:`repo_root`).

    There is no settings-level ``datasets`` fallback.

    The default runtime catalog is populated from builtin case entries via
    :func:`catalog_config_from_entries`; custom deployments may pass an explicit
    :attr:`catalog` row list.
    """

    catalog: list[DatasetEntryConfig] = Field(
        default_factory=list,
        description=(
            "Lossless dataset catalog rows. Runtime wiring supplies the final merged "
            "catalog for a definitions build."
        ),
    )
    local_overrides: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Force local paths by dataset ``alias`` or ``alias@version``. Bypasses "
            "env vars and source resolution."
        ),
    )
    repo_root: str | None = Field(
        default=None,
        description=(
            "Base directory for relative local ``source`` paths. Settings-backed "
            "wiring supplies the active settings file's directory; falls back to "
            "the empiroar workspace root when unset."
        ),
    )
    cache_root: str | None = Field(
        default=None,
        description=(
            "Root directory remote sources are materialized into "
            "(``{version}/{alias}`` subdirs). Falls back to settings "
            "``paths.reference_cache_dir``."
        ),
    )
    force_download: bool = Field(
        default=False,
        description="Refresh remote datasets even when a completed cache entry exists.",
    )
    gcs_bearer_token: str | None = Field(
        default=None,
        description="Bearer token used for GCS dataset materialization.",
    )

    def _registry(self) -> DatasetRegistry:
        catalog = DatasetCatalogRegistry().register_many(
            DatasetCatalogEntry(
                alias=entry.alias,
                source=entry.source,
                version=entry.version,
                kind=entry.kind,
                source_mode=entry.source_mode,
            )
            for entry in self.catalog
        )
        return DatasetRegistry(
            catalog,
            local_overrides=self.local_overrides,
            repo_root=to_upath(self.repo_root) if self.repo_root else None,
            cache_root=to_upath(self.cache_root) if self.cache_root else None,
            reference_settings=ReferenceSettings(
                force_download=self.force_download,
                gcs_bearer_token=self.gcs_bearer_token,
            ),
        )

    def resolve(self, ref: DatasetRef | str) -> ResolvedDataset:
        """Resolve a dataset reference to a local path with provenance.

        Args:
            ref: :class:`~empiroar.testkit.core.primitives.DatasetRef` or its
                string form (``id`` or ``id@version``).

        Returns:
            Resolved dataset id, version, and local filesystem path.

        Raises:
            DatasetResolutionError: If the id is absent from the catalog or no
                resolution source yields a path.
        """
        if isinstance(ref, str):
            ref = DatasetRef.parse(ref)
        return self._registry().resolve(ref)

    def resolve_path(self, ref: DatasetRef | str) -> str:
        """Return the local filesystem path for a dataset reference.

        Convenience wrapper around :meth:`resolve` for callers that only need
        the path string.

        Args:
            ref: Dataset reference to resolve.

        Returns:
            Local filesystem path as a string.
        """
        return str(self.resolve(ref).path)

    def annotate_tool_execution(
        self,
        execution: ToolExecution,
        case_datasets: dict[str, DatasetRef | str],
    ) -> tuple[ToolExecution, dict[str, str]]:
        """Resolve ``$``-prefixed dataset inputs and record provenance on the execution.

        Tool inputs that reference a case dataset slot (e.g. ``"$genetic"``) are looked
        up in ``case_datasets``, resolved to local paths via :meth:`resolve`, and
        recorded on a copy of ``execution`` in ``datasets_used``. Upstream ``@`` refs
        are left unchanged.

        Args:
            execution: Tool execution whose ``inputs`` may contain ``$`` slot refs.
            case_datasets: Case slot name to dataset ref mapping from the test case.

        Returns:
            A tuple of the annotated execution (with ``datasets_used`` populated) and
            a map from input parameter name to resolved filesystem path.

        Raises:
            DatasetResolutionError: If a ``$`` ref names a slot missing from
                ``case_datasets``, or if a referenced dataset cannot be resolved.
        """

        parsed_datasets = {
            name: ref if isinstance(ref, DatasetRef) else DatasetRef.parse(ref)
            for name, ref in case_datasets.items()
        }
        annotated, paths = self._registry().annotate_tool_execution(
            execution,
            parsed_datasets,
        )
        return annotated, {name: str(path) for name, path in paths.items()}

    def provenance_for_execution(
        self,
        execution: ToolExecution,
        case_datasets: dict[str, DatasetRef | str],
    ) -> dict[str, Any]:
        """Summarize dataset ids and versions used by a tool execution.

        Runs :meth:`annotate_tool_execution` and extracts a compact provenance map
        suitable for materialization metadata or check payloads.

        Args:
            execution: Tool execution whose ``inputs`` may reference case datasets.
            case_datasets: Case slot name to dataset ref mapping from the test case.

        Returns:
            Mapping from dataset slot name to ``{"id": ..., "version": ...}`` for
            each resolved ``$`` input.

        Raises:
            DatasetResolutionError: Propagated from :meth:`annotate_tool_execution`
                when resolution fails.
        """
        annotated, _ = self.annotate_tool_execution(execution, case_datasets)
        return {
            slot: {"id": ref.alias, "version": ref.version}
            for slot, ref in annotated.datasets_used.items()
        }

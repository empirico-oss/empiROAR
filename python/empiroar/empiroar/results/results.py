"""Analysis result classes for empiroar outputs.

This module owns the whole read side of the ``results`` layer: the analysis
readers, :class:`RoarDataset`, and the closed tool-to-reader table
(:data:`_TOOL_READERS`) behind :func:`open_results` — the single dispatch a
tool's run output resolves through. Keeping the table in the module that
defines the readers it binds means the readers' ``from_run`` classmethods
delegate to :func:`open_results` directly: one module, no import cycle, and a
reader factory can never disagree with the table about which reader a tool
feeds.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Iterator
from functools import cached_property
from pathlib import Path
from typing import Any, Generic, Self, TypeVar, cast

import empiroar.core._empiroar as _ext
import pyarrow
import pyarrow.dataset
import pyarrow.fs
from empiroar.core import Tool
from empiroar.core.experimental import experimental
from empiroar.core.inputs import InputRef
from empiroar.core.runs import (
    ConditionalRunHandle,
)
from empiroar.results.accessors.logs import LogsAccessor
from empiroar.results.accessors.metadata import MetadataAccessor
from empiroar.results.accessors.results import ResultsAccessor
from empiroar.results.accessors.roar import RoarVariantsAccessor
from empiroar.results.engines.arrow import (
    ArrowParquetResultsEngine,
    JsonlMetadataEngine,
)
from empiroar.results.engines.ld import LdParquetEngine
from empiroar.results.engines.logs import FilesystemLogsEngine
from empiroar.results.engines.protocols import LogsEngine, MetadataEngine, ResultsEngine
from empiroar.results.engines.roar import RoarDatasetSource
from empiroar.results.filesystem import ResultStorage
from empiroar.results.gwas_output_schema import resolve_gwas_schema
from empiroar.results.location import (
    ResultLocation,
    ipc_bytes_to_schema,
    result_location_from_path,
)
from empiroar.results.records.ld_prune import LdPrunePartition
from empiroar.results.records.roar import RoarDatasetSummary
from empiroar.results.records.multicombo import MulticomboManifestRecord
from empiroar.results.records.metadata import (
    GrmRunMetadata,
    GwasFilterRunMetadata,
    GwasConditionalRunMetadata,
    GwasRunMetadata,
    LdClumpRunMetadata,
    LdPruneRunMetadata,
    LdReportRunMetadata,
    MetaRunMetadata,
    MulticomboRunMetadata,
    PairwiseMrRunMetadata,
    PcaProjectRunMetadata,
    PcaRunMetadata,
    PhenoAssocRunMetadata,
    SampleQcRunMetadata,
    SusiexRunMetadata,
    VariantQcRunMetadata,
    WgrRunMetadata,
)
from empiroar.results.records.results import (
    GwasResultRecord,
    LdClumpRecord,
    LdPairRecord,
    MetaResultRecord,
    MrInstrumentRecord,
    MrResultRecord,
    PhenoAssocResultRecord,
    SampleQcResultRecord,
    VariantQcResultRecord,
    WgrResultRecord,
)
from empiroar.results.translators.metadata import (
    GrmMetadataTranslator,
    GwasConditionalMetadataTranslator,
    GwasMetadataTranslator,
    LdClumpMetadataTranslator,
    LdPruneMetadataTranslator,
    LdReportMetadataTranslator,
    MetaMetadataTranslator,
    GwasFilterMetadataTranslator,
    MulticomboMetadataTranslator,
    PairwiseMrMetadataTranslator,
    PcaMetadataTranslator,
    PcaProjectMetadataTranslator,
    PhenoAssocMetadataTranslator,
    SampleQcMetadataTranslator,
    SusiexMetadataTranslator,
    VariantQcMetadataTranslator,
    WgrMetadataTranslator,
)
from empiroar.results.translators.results import (
    GwasRecordTranslator,
    LdClumpRecordTranslator,
    LdPairRecordTranslator,
    MetaRecordTranslator,
    MrInstrumentRecordTranslator,
    MrRecordTranslator,
    PhenoAssocRecordTranslator,
    SampleQcRecordTranslator,
    VariantQcRecordTranslator,
    WgrRecordTranslator,
)

TRecord = TypeVar(
    "TRecord",
    GwasResultRecord,
    WgrResultRecord,
    MetaResultRecord,
    PhenoAssocResultRecord,
    MrResultRecord,
    MrInstrumentRecord,
    VariantQcResultRecord,
    SampleQcResultRecord,
)
TMetadata = TypeVar(
    "TMetadata",
    GwasRunMetadata,
    WgrRunMetadata,
    MetaRunMetadata,
    PhenoAssocRunMetadata,
    PairwiseMrRunMetadata,
)


def _require_run_tool(
    handle: Any,
    expected: _ext.Tool[Any, Any] | frozenset[_ext.Tool[Any, Any]],
    reader: type,
) -> None:
    """Validate a native run handle's tool identity for a ``from_run`` factory.

    Every reader's ``from_run`` funnels through this one check: the handle a
    ``config.run()`` call returned names the tool that wrote the
    output, and the reader must see its own tool (or, for
    :class:`~empiroar.results.RoarDataset`, one of the four roar-writing tools)
    before it opens anything. The stub's ``RunHandle[C, R]`` narrowing is
    static only — without this check a wrong-tool handle would open a path the
    wrong engine wrote and let the reader guess a layout from it.

    Args:
        handle: the native run handle passed to ``from_run``. Anything without
            a ``Tool`` descriptor — including legacy ``core.runs`` wrapper
            handles, which carried ``command_kind`` instead — is
            rejected here rather than failing later with an ``AttributeError``.
        expected: the tool, or set of tools, whose runs the reader accepts.
            Parameterized with ``Any`` so every tool's descriptor — whatever
            reader it binds — is accepted here; identity, not the bindings, is
            what this check compares.
        reader: the reader class, named in the error messages.

    Raises:
        TypeError: If ``handle`` carries no tool descriptor, or its tool is
            not in ``expected``.
    """
    tool = getattr(handle, "tool", None)
    if not isinstance(tool, _ext.Tool):
        raise TypeError(
            f"{reader.__name__}.from_run expects a native RunHandle from "
            f"config.run(); got {type(handle).__name__!r}"
        )
    expected_tools = (
        expected if isinstance(expected, frozenset) else frozenset({expected})
    )
    if tool not in expected_tools:
        expected_names = ", ".join(
            repr(t.name) for t in sorted(expected_tools, key=lambda t: t.name)
        )
        raise TypeError(
            f"{reader.__name__}.from_run expects a run of tool {expected_names}, "
            f"got {tool.name!r}"
        )


@dataclasses.dataclass(frozen=True)
class _RunIdentity:
    """The run a reader was opened from; all ``None`` for a bare-path open.

    One frozen record behind ``__empiroar_input__`` on every reader that can
    feed a downstream tool config. A reader holds it as ``_run_identity``
    (the all-``None`` :data:`_NO_RUN_IDENTITY` until something better is
    known), and :func:`open_results` — the single point ``from_run``,
    workflows ``get_results()``, and session reopens all open through —
    writes a fresh instance carrying the identity it was told. Keeping the
    state one named record, rather than loose attributes, is what lets
    ``__empiroar_input__`` build the whole reference from it in one call.

    Attributes:
        tool: the producing tool's name (``Tool.name``), or ``None`` when the
            reader was opened from a bare path with no tool context.
        run_id: the native run id (``RunHandle.run_id``, or a workflow
            step's recorded run id), or ``None`` when unknown.
        workflow_run_id: the workflows run id of the ``ToolRun`` that opened
            the reader, or ``None`` outside workflows.
    """

    tool: str | None = None
    run_id: str | None = None
    workflow_run_id: str | None = None

    def input_ref(self, *, kind: str, path: str) -> InputRef:
        """Build the :class:`~empiroar.core.inputs.InputRef` for ``path``.

        Args:
            kind: the reader's fixed class name (``"GwasResults"``,
                ``"WgrResults"``, ``"RoarDataset"``); fixed per class, so a
                subclass reports the base kind.
            path: the reader's ``output_path`` — what a downstream config
                stores as its field value.

        Returns:
            The input reference: this identity plus the kind and path.
        """
        return InputRef(
            kind=kind,
            path=path,
            tool=self.tool,
            run_id=self.run_id,
            workflow_run_id=self.workflow_run_id,
        )


# The identity a reader opens with unless one is bound: `from_path` and any
# open that knows no run leave this default in place, so `__empiroar_input__`
# reports all-`None` identity fields rather than absent ones.
_NO_RUN_IDENTITY = _RunIdentity()


class _BaseAnalysisResults(Generic[TRecord, TMetadata]):
    _RUN_PREFIXES: tuple[str, ...] = ()

    def __init__(
        self,
        location: ResultLocation,
        results: ResultsAccessor[TRecord],
        metadata: MetadataAccessor[TMetadata],
        logs: LogsAccessor,
    ) -> None:
        self.output_path = location.output_path
        self.results = results
        self.metadata = metadata
        self.logs = logs

    @classmethod
    def _schema_ipc_bytes(cls) -> bytes:
        raise NotImplementedError

    @classmethod
    def get_schema(cls) -> pyarrow.Schema:
        return ipc_bytes_to_schema(cls._schema_ipc_bytes())

    @classmethod
    def _default_results_engine(cls, location: ResultLocation) -> ResultsEngine:
        return ArrowParquetResultsEngine(
            storage=location.storage,
            schema=location.schema,
        )

    @classmethod
    def _default_metadata_engine(cls, location: ResultLocation) -> MetadataEngine:
        return JsonlMetadataEngine(
            filesystem=location.filesystem,
            root_path=location.root_prefix,
            run_prefixes=cls._RUN_PREFIXES,
        )

    @classmethod
    def _default_logs_engine(cls, location: ResultLocation) -> LogsEngine:
        return FilesystemLogsEngine(
            filesystem=location.filesystem,
            root_path=location.root_prefix,
            # The storage's own scheme prefix (gs://, s3://, None for local):
            # pyarrow's type_name for the fsspec-backed remote filesystem is
            # "py::fsspec+gs"/"py::fsspec+s3", which a type-name table cannot
            # be trusted to map -- cloud logs must keep their cloud URIs.
            uri_prefix=location.storage.uri_prefix,
        )

    @classmethod
    def _run_root_locations(
        cls, run_root: str, table_subdir: str
    ) -> tuple[ResultLocation, ResultLocation]:
        """Resolve `(table_location, root_location)` for a multi-table run.

        An analysis that writes **several** tables under one output root puts each in
        its own subdirectory and the metadata sidecar in `metadata/` beside them. A
        single path therefore cannot serve both engines: the table directory has no
        `metadata/`, and the root has no parquet. Callers point the results engine at
        the table location and metadata/logs at the root one.

        Returns the locations rather than a constructed reader because the base class
        does not know a subclass's constructor signature -- each reader assembles
        itself from these.

        Single-table analyses (GWAS, WGR, pheno-assoc) write rows and sidecar under
        one root and need none of this, which is why it is here rather than in
        `result_location_from_path`.
        """
        schema_ipc = cls._schema_ipc_bytes()
        table_path = f"{run_root.rstrip('/')}/{table_subdir}"
        return (
            result_location_from_path(table_path, schema_ipc=schema_ipc),
            result_location_from_path(run_root, schema_ipc=schema_ipc),
        )


def _first_gwas_file_schema(location: ResultLocation) -> pyarrow.Schema | None:
    """Footer of the first parquet file, plus Hive keys from its path."""
    import pyarrow.parquet as pq

    root = location.root_prefix.rstrip("/")
    try:
        infos = location.filesystem.get_file_info(
            pyarrow.fs.FileSelector(root, recursive=True)
        )
    except (FileNotFoundError, OSError):
        return None
    files = sorted(
        info.path
        for info in infos
        if info.type == pyarrow.fs.FileType.File and info.path.endswith(".parquet")
    )
    if not files:
        return None
    path = files[0]
    footer = pq.read_schema(location.filesystem.open_input_file(path))
    hive = [
        segment.split("=", 1)[0]
        for segment in path[len(root) :].split("/")
        if "=" in segment
    ]
    return pyarrow.schema(
        [footer.field(name) for name in footer.names]
        + [pyarrow.field(name, pyarrow.string()) for name in hive]
    )


class GwasResults(_BaseAnalysisResults[GwasResultRecord, GwasRunMetadata]):
    _RUN_PREFIXES = ("gwas_run__",)

    # Bound by `open_results` when the reader is opened knowing its run;
    # `from_path` leaves the all-None default.
    _run_identity: _RunIdentity = _NO_RUN_IDENTITY

    @classmethod
    def _schema_ipc_bytes(cls) -> bytes:
        return _ext.gwas_results_schema_ipc()

    def __init__(
        self,
        location: ResultLocation,
        *,
        results_engine: ResultsEngine | None = None,
        metadata_engine: MetadataEngine | None = None,
        logs_engine: LogsEngine | None = None,
    ) -> None:
        meta_eng = (
            metadata_engine
            if metadata_engine is not None
            else self._default_metadata_engine(location)
        )
        if results_engine is None:
            location = dataclasses.replace(
                location, schema=self._resolved_schema(location, meta_eng)
            )
        results_eng = (
            results_engine
            if results_engine is not None
            else self._default_results_engine(location)
        )
        logs_eng = (
            logs_engine
            if logs_engine is not None
            else self._default_logs_engine(location)
        )
        super().__init__(
            location=location,
            results=ResultsAccessor(
                engine=results_eng,
                translator=GwasRecordTranslator(location.schema),
            ),
            metadata=MetadataAccessor(
                engine=meta_eng,
                translator=GwasMetadataTranslator(),
            ),
            logs=LogsAccessor(engine=logs_eng),
        )

    def __empiroar_input__(self) -> InputRef:
        """Stand in for ``self.output_path`` on a downstream tool config.

        Returns:
            The input reference (see :mod:`empiroar.core.inputs`): this
            reader's fixed kind, its output path, and the run identity it
            was opened with — all-``None`` identity fields for a bare-path
            open.
        """
        return self._run_identity.input_ref(kind="GwasResults", path=self.output_path)

    @classmethod
    def _resolved_schema(
        cls, location: ResultLocation, metadata: MetadataEngine
    ) -> pyarrow.Schema:
        sidecars = []
        for path in metadata.list_files():
            run_id = path.rsplit("/", 1)[-1]
            for prefix in cls._RUN_PREFIXES:
                if run_id.startswith(prefix) and run_id.endswith(".jsonl"):
                    run_id = run_id[len(prefix) : -len(".jsonl")]
                    break
            sidecars.append((run_id, metadata.get(run_id)))
        return resolve_gwas_schema(
            location.schema,
            sidecars,
            lambda: _first_gwas_file_schema(location),
            root=location.output_path,
        )

    @classmethod
    def from_path(cls, path: str) -> Self:
        loc = result_location_from_path(path, schema_ipc=cls._schema_ipc_bytes())
        return cls(loc)

    @classmethod
    def from_run(
        cls, handle: _ext.RunHandle[_ext.GwasConfig, GwasResults]
    ) -> GwasResults:
        """Open the run a native ``GwasConfig(...).run()`` handle describes.

        Tool identity is validated and the reader resolved through
        :func:`empiroar.results.open_results` — the single tool-to-reader table
        — so this factory and the table cannot disagree about which reader a
        gwas run feeds. The handle's run id is threaded through, so the
        reader's ``__empiroar_input__`` names the native run that produced it.
        The return is the concrete reader (not ``Self``): the
        table, not ``cls``, constructs it.
        """
        _require_run_tool(handle, _ext.GwasConfig.tool(), cls)
        return open_results(handle.tool, handle.output_path, run_id=handle.run_id)


class MetaResults(_BaseAnalysisResults[MetaResultRecord, MetaRunMetadata]):
    """Load meta-analysis results and their run metadata.

    One output root may hold sidecars for either aggregator, one per method
    (``meta_ivw_fe__{run_id}.jsonl``, ``meta_ivw_re_dl__{run_id}.jsonl``).
    ``metadata.get(run_id)`` finds whichever exists and raises ``ValueError``
    when both do.
    """

    _RUN_PREFIXES = ("meta_ivw_fe__", "meta_ivw_re_dl__")

    @classmethod
    def _schema_ipc_bytes(cls) -> bytes:
        return _ext.meta_results_schema_ipc()

    def __init__(
        self,
        location: ResultLocation,
        *,
        results_engine: ResultsEngine | None = None,
        metadata_engine: MetadataEngine | None = None,
        logs_engine: LogsEngine | None = None,
    ) -> None:
        results_eng = (
            results_engine
            if results_engine is not None
            else self._default_results_engine(location)
        )
        meta_eng = (
            metadata_engine
            if metadata_engine is not None
            else self._default_metadata_engine(location)
        )
        logs_eng = (
            logs_engine
            if logs_engine is not None
            else self._default_logs_engine(location)
        )
        super().__init__(
            location=location,
            results=ResultsAccessor(
                engine=results_eng,
                translator=MetaRecordTranslator(location.schema),
            ),
            metadata=MetadataAccessor(
                engine=meta_eng,
                translator=MetaMetadataTranslator(),
            ),
            logs=LogsAccessor(engine=logs_eng),
        )

    @classmethod
    def from_path(cls, path: str) -> Self:
        loc = result_location_from_path(path, schema_ipc=cls._schema_ipc_bytes())
        return cls(loc)

    @classmethod
    def from_run(
        cls, handle: _ext.RunHandle[_ext.MetaConfig, MetaResults]
    ) -> MetaResults:
        """Open the run a native ``MetaConfig(...).run()`` handle describes.

        Validated and delegated as :meth:`GwasResults.from_run` does.
        """
        _require_run_tool(handle, _ext.MetaConfig.tool(), cls)
        return open_results(handle.tool, handle.output_path)


class WgrResults(_BaseAnalysisResults[WgrResultRecord, WgrRunMetadata]):
    _RUN_PREFIXES = ("wgr_run__",)

    # Bound by `open_results` when the reader is opened knowing its run;
    # `from_path` leaves the all-None default.
    _run_identity: _RunIdentity = _NO_RUN_IDENTITY

    @classmethod
    def _schema_ipc_bytes(cls) -> bytes:
        return _ext.wgr_schema_ipc()

    def __init__(
        self,
        location: ResultLocation,
        *,
        results_engine: ResultsEngine | None = None,
        metadata_engine: MetadataEngine | None = None,
        logs_engine: LogsEngine | None = None,
    ) -> None:
        results_eng = (
            results_engine
            if results_engine is not None
            else self._default_results_engine(location)
        )
        meta_eng = (
            metadata_engine
            if metadata_engine is not None
            else self._default_metadata_engine(location)
        )
        logs_eng = (
            logs_engine
            if logs_engine is not None
            else self._default_logs_engine(location)
        )
        super().__init__(
            location=location,
            results=ResultsAccessor(
                engine=results_eng,
                translator=WgrRecordTranslator(location.schema),
            ),
            metadata=MetadataAccessor(
                engine=meta_eng,
                translator=WgrMetadataTranslator(),
            ),
            logs=LogsAccessor(engine=logs_eng),
        )

    def __empiroar_input__(self) -> InputRef:
        """Stand in for ``self.output_path`` on a downstream tool config.

        Returns:
            The input reference (see :mod:`empiroar.core.inputs`): this
            reader's fixed kind, its output path, and the run identity it
            was opened with — all-``None`` identity fields for a bare-path
            open.
        """
        return self._run_identity.input_ref(kind="WgrResults", path=self.output_path)

    @classmethod
    def from_path(cls, path: str) -> Self:
        loc = result_location_from_path(path, schema_ipc=cls._schema_ipc_bytes())
        return cls(loc)

    @classmethod
    def from_run(cls, handle: _ext.RunHandle[_ext.WgrConfig, WgrResults]) -> WgrResults:
        """Open the run a native ``WgrConfig(...).run()`` handle describes.

        Validated and delegated as :meth:`GwasResults.from_run` does, with the
        handle's run id threaded into the reader's input identity.
        """
        _require_run_tool(handle, _ext.WgrConfig.tool(), cls)
        return open_results(handle.tool, handle.output_path, run_id=handle.run_id)


class PhenoAssocResults(
    _BaseAnalysisResults[PhenoAssocResultRecord, PhenoAssocRunMetadata]
):
    _RUN_PREFIXES = ("pheno_assoc_run__",)

    @classmethod
    def _schema_ipc_bytes(cls) -> bytes:
        return _ext.pheno_assoc_results_schema_ipc()

    def __init__(
        self,
        location: ResultLocation,
        *,
        results_engine: ResultsEngine | None = None,
        metadata_engine: MetadataEngine | None = None,
        logs_engine: LogsEngine | None = None,
    ) -> None:
        results_eng = (
            results_engine
            if results_engine is not None
            else self._default_results_engine(location)
        )
        meta_eng = (
            metadata_engine
            if metadata_engine is not None
            else self._default_metadata_engine(location)
        )
        logs_eng = (
            logs_engine
            if logs_engine is not None
            else self._default_logs_engine(location)
        )
        super().__init__(
            location=location,
            results=ResultsAccessor(
                engine=results_eng,
                translator=PhenoAssocRecordTranslator(location.schema),
            ),
            metadata=MetadataAccessor(
                engine=meta_eng,
                translator=PhenoAssocMetadataTranslator(),
            ),
            logs=LogsAccessor(engine=logs_eng),
        )

    @classmethod
    def from_path(cls, path: str) -> Self:
        loc = result_location_from_path(path, schema_ipc=cls._schema_ipc_bytes())
        return cls(loc)

    @classmethod
    def from_run(
        cls,
        handle: _ext.RunHandle[_ext.PhenoAssocConfig, PhenoAssocResults],
    ) -> PhenoAssocResults:
        """Open the run a native ``PhenoAssocConfig(...).run()`` handle describes.

        Validated and delegated as :meth:`GwasResults.from_run` does.
        """
        _require_run_tool(handle, _ext.PhenoAssocConfig.tool(), cls)
        return open_results(handle.tool, handle.output_path)


@experimental(reason="partitioned on outcome_id alone; see the class docstring")
class MrResults(_BaseAnalysisResults[MrResultRecord, PairwiseMrRunMetadata]):
    """Load `mr_results` from ``empiroar experimental mr``.

    **A prototype reader.** Columns, the metadata payload, and this class itself may
    change without a deprecation cycle -- see ``empiroar-experimental``'s crate docs.

    One row per (exposure, outcome, method), partitioned on ``outcome_id`` alone --
    so filtering by outcome prunes directories, while filtering by exposure reads
    every partition. That is deliberate: partitioning on both would mean one Hive
    directory per *pair*, which is quadratic in traits.

    Use :class:`MrInstrumentsResults` for the per-variant rows behind an estimate.
    """

    _RUN_PREFIXES = ("causal_pairwise_mr__",)
    _TABLE_SUBDIR = "mr_results"

    @classmethod
    def _schema_ipc_bytes(cls) -> bytes:
        return _ext.mr_results_schema_ipc()

    def __init__(
        self,
        location: ResultLocation,
        *,
        results_engine: ResultsEngine | None = None,
        metadata_engine: MetadataEngine | None = None,
        logs_engine: LogsEngine | None = None,
    ) -> None:
        results_eng = (
            results_engine
            if results_engine is not None
            else self._default_results_engine(location)
        )
        meta_eng = (
            metadata_engine
            if metadata_engine is not None
            else self._default_metadata_engine(location)
        )
        logs_eng = (
            logs_engine
            if logs_engine is not None
            else self._default_logs_engine(location)
        )
        super().__init__(
            location=location,
            results=ResultsAccessor(
                engine=results_eng,
                translator=MrRecordTranslator(location.schema),
            ),
            metadata=MetadataAccessor(
                engine=meta_eng,
                translator=PairwiseMrMetadataTranslator(),
            ),
            logs=LogsAccessor(engine=logs_eng),
        )

    @classmethod
    def from_path(cls, path: str) -> Self:
        """Open the table directory itself (``<run_root>/mr_results``).

        Results read correctly; **metadata and logs do not**, because the sidecar
        lives at the run root beside this directory rather than inside it. Use
        :meth:`from_run_root` unless only the rows are wanted.
        """
        loc = result_location_from_path(path, schema_ipc=cls._schema_ipc_bytes())
        return cls(loc)

    @classmethod
    def from_run(cls, handle: _ext.RunHandle[_ext.MrConfig, MrResults]) -> Self:
        """Open the run a native ``MrConfig(...).run()`` handle describes.

        The handle's ``output_path`` is the run root, so this is
        :meth:`from_run_root` with the path already in hand.
        """
        _require_run_tool(handle, _ext.MrConfig.tool(), cls)
        return cls.from_run_root(handle.output_path)

    @classmethod
    def from_run_root(cls, run_root: str) -> Self:
        """Open a run's output root -- what the CLI's ``--output`` was given.

        The constructor to prefer. A pairwise-MR run writes each table into its own
        subdirectory of one root and the metadata sidecar into ``metadata/`` beside
        them, so the table path alone cannot find the sidecar and the root alone
        cannot find the rows. This resolves both from the one path a caller actually
        has.
        """
        table_loc, root_loc = cls._run_root_locations(run_root, cls._TABLE_SUBDIR)
        return cls(
            table_loc,
            results_engine=cls._default_results_engine(table_loc),
            metadata_engine=cls._default_metadata_engine(root_loc),
            logs_engine=cls._default_logs_engine(root_loc),
        )


@experimental(reason="shares the run metadata sidecar with MrResults")
class MrInstrumentsResults(
    _BaseAnalysisResults[MrInstrumentRecord, PairwiseMrRunMetadata]
):
    """Load `mr_instruments` from ``empiroar experimental mr``.

    **A prototype reader**, as for :class:`MrResults`.

    Every candidate variant for every fitted pair, selected or not, which is what
    makes an estimate auditable. Shares the run's metadata sidecar with
    :class:`MrResults` -- the two tables come from one stage and one run id.
    """

    _RUN_PREFIXES = ("causal_pairwise_mr__",)
    _TABLE_SUBDIR = "mr_instruments"

    @classmethod
    def _schema_ipc_bytes(cls) -> bytes:
        return _ext.mr_instruments_results_schema_ipc()

    def __init__(
        self,
        location: ResultLocation,
        *,
        results_engine: ResultsEngine | None = None,
        metadata_engine: MetadataEngine | None = None,
        logs_engine: LogsEngine | None = None,
    ) -> None:
        results_eng = (
            results_engine
            if results_engine is not None
            else self._default_results_engine(location)
        )
        meta_eng = (
            metadata_engine
            if metadata_engine is not None
            else self._default_metadata_engine(location)
        )
        logs_eng = (
            logs_engine
            if logs_engine is not None
            else self._default_logs_engine(location)
        )
        super().__init__(
            location=location,
            results=ResultsAccessor(
                engine=results_eng,
                translator=MrInstrumentRecordTranslator(location.schema),
            ),
            metadata=MetadataAccessor(
                engine=meta_eng,
                translator=PairwiseMrMetadataTranslator(),
            ),
            logs=LogsAccessor(engine=logs_eng),
        )

    @classmethod
    def from_path(cls, path: str) -> Self:
        """Open the table directory itself. See :meth:`MrResults.from_path` for the
        metadata caveat."""
        loc = result_location_from_path(path, schema_ipc=cls._schema_ipc_bytes())
        return cls(loc)

    @classmethod
    def from_run(cls, handle: _ext.RunHandle[_ext.MrConfig, MrResults]) -> Self:
        """Open the same run's instrument rows a native MR handle describes.

        The run is the one whose typed reader is :class:`MrResults`; this
        reader loads the ``mr_instruments`` table from that run's root,
        sharing its metadata sidecar (one stage, one run id).
        """
        _require_run_tool(handle, _ext.MrConfig.tool(), cls)
        return cls.from_run_root(handle.output_path)

    @classmethod
    def from_run_root(cls, run_root: str) -> Self:
        """Open a run's output root. See :meth:`MrResults.from_run_root`."""
        table_loc, root_loc = cls._run_root_locations(run_root, cls._TABLE_SUBDIR)
        return cls(
            table_loc,
            results_engine=cls._default_results_engine(table_loc),
            metadata_engine=cls._default_metadata_engine(root_loc),
            logs_engine=cls._default_logs_engine(root_loc),
        )


_LD_OUTPUT_FILE_SUFFIXES = (
    ".parquet",
    ".json",
    ".jsonl",
    ".tsv",
    ".csv",
    ".txt",
)


def _path_looks_like_ld_output_file(path: str) -> bool:
    """True when ``path`` ends in an LD report file suffix.

    A sharded report directory may also end in ``.parquet``. Callers that
    already know the path is a directory must not use this.
    """
    name = path.rstrip("/").rsplit("/", 1)[-1]
    return name.endswith(_LD_OUTPUT_FILE_SUFFIXES)


def _looks_partitioned(location: ResultLocation) -> bool:
    """Whether an LD output path names a sharded report directory.

    A path without a handle carries no ``partition_shard_rows``, so the
    filesystem decides: an existing directory is sharded (even one named
    ``*.parquet``), an existing file is not, and a missing path follows its
    suffix.
    """
    info = location.filesystem.get_file_info(location.root_prefix)
    if info.type == pyarrow.fs.FileType.Directory:
        return True
    if info.type == pyarrow.fs.FileType.File:
        return False
    return not _path_looks_like_ld_output_file(location.output_path)


def _metadata_root(location: ResultLocation) -> str:
    """Directory that owns ``metadata/`` for an LD output path."""
    return _ext.ld_report_output_root(
        location.output_path, _looks_partitioned(location)
    )


def _output_root_storage(output_root: str) -> ResultStorage:
    """Build the result storage for a run's recorded ``output_root``.

    Shared by the clump and prune run-scoped readers: the envelope's
    recorded root — not the path the reader was opened through, which may
    be an alias — is the authoritative base for the run's recorded
    output-relative paths. A local root that is missing or is not a
    directory would otherwise surface either as obstore's ``GenericError``
    from ``LocalStore`` construction (a "cannot canonicalize filesystem
    root" that names neither the run nor the root) or, for a path occupied
    by a regular file, as a bare artifact-path error only when a read
    finally touches the store, so both cases are translated into a clear
    ``FileNotFoundError``. The check is deliberately narrow — local scheme
    only, directory existence — so authorization and every other
    construction or listing failure keeps propagating unchanged, and the
    cumulative ``from_path`` readers (which go through
    ``result_location_from_path``, not this helper) keep their own
    missing-root contract.

    Args:
        output_root: The ``output_root`` the run's metadata envelope
            recorded, as a path string.

    Returns:
        Storage rooted at the recorded output root.

    Raises:
        FileNotFoundError: If the recorded root is local and missing, not
            a directory, or inaccessible — the run's recorded artifact
            paths cannot be resolved without it.
    """
    spec = _ext.extract_filesystem_spec(output_root)
    if spec.scheme == _ext.Scheme.Local and not Path(spec.root_prefix).is_dir():
        raise FileNotFoundError(
            f"the run's recorded output root {output_root!r} is missing or "
            "inaccessible on the local filesystem; the recorded artifact "
            "paths cannot be resolved without it"
        )
    return ResultStorage.create(spec)


class LdPairsResults:
    """Load the window LD report (pairs) parquet produced by ``empiroar ld``.

    The pairs parquet may be a single file or, when ``partition_shard_rows > 0``,
    a directory of ``chrom=<C>/part-NNNN.parquet`` shards. Run metadata is the
    envelope at ``{parent}/metadata/ld_run__{run_id}.jsonl`` (the parent of a
    single file, or the shard directory itself). A missing ``*.parquet`` path
    uses that parent even when the path does not exist yet. ``metadata.get(run_id)``
    reads that sidecar.
    """

    _RUN_PREFIXES = ("ld_run__",)

    @classmethod
    def _schema_ipc_bytes(cls) -> bytes:
        return _ext.ld_pairs_schema_ipc()

    @classmethod
    def get_schema(cls) -> pyarrow.Schema:
        return ipc_bytes_to_schema(cls._schema_ipc_bytes())

    def __init__(
        self,
        location: ResultLocation,
        *,
        results_engine: ResultsEngine | None = None,
        metadata_root: str | None = None,
    ) -> None:
        engine = (
            results_engine
            if results_engine is not None
            else LdParquetEngine(storage=location.storage, schema=location.schema)
        )
        self.output_path = location.output_path
        meta_root = (
            metadata_root if metadata_root is not None else _metadata_root(location)
        )
        meta_loc = result_location_from_path(
            meta_root, schema_ipc=self._schema_ipc_bytes()
        )
        self.metadata: MetadataAccessor[LdReportRunMetadata] = MetadataAccessor(
            engine=JsonlMetadataEngine(
                filesystem=meta_loc.filesystem,
                root_path=meta_loc.root_prefix,
                run_prefixes=self._RUN_PREFIXES,
            ),
            translator=LdReportMetadataTranslator(),
        )
        self.results: ResultsAccessor[LdPairRecord] = ResultsAccessor(
            engine=engine,
            translator=LdPairRecordTranslator(location.schema),
        )

    @classmethod
    def from_path(cls, path: str) -> Self:
        loc = result_location_from_path(path, schema_ipc=cls._schema_ipc_bytes())
        return cls(loc)

    @classmethod
    def from_run(
        cls, handle: _ext.RunHandle[_ext.LdConfig, LdPairsResults]
    ) -> LdPairsResults:
        """Open the run a native ``LdConfig(...).run()`` handle describes.

        Validated and delegated as :meth:`GwasResults.from_run` does.
        """
        _require_run_tool(handle, _ext.LdConfig.tool(), cls)
        return open_results(handle.tool, handle.output_path)


# The three files one prune partition writes, and the Hive segment prefixes
# of a prune listing key. `file_names(part)` on the writer side names these
# same members.
_PRUNE_MEMBER_NAMES = ("prune.in", "prune.out", "clusters.tsv")
_SAMPLE_SET_SEGMENT = "sample_set_id="
_CHROM_SEGMENT = "chrom="
_PRUNE_PART_SUFFIX = ".part-"


def _parse_prune_member_name(name: str) -> tuple[str, int] | None:
    """Classify one prune partition member name.

    Args:
        name: The final path segment of a listing key inside a
            ``sample_set_id=<ss>/chrom=<chrom>/`` partition directory.

    Returns:
        ``(base, part)`` — the member's base name and its part index, ``-1``
        for the unnumbered base triple — or ``None`` for names that are not
        prune members at all (``.claim``, notes, unrelated files), which the
        caller ignores.

    Raises:
        ValueError: If the name is a recognized base followed by ``.part-``
            with an empty or non-digit suffix — a truncated or malformed
            part member must not pass silently as ignorable content.
    """
    for base in _PRUNE_MEMBER_NAMES:
        if name == base:
            return (base, -1)
        if name.startswith(base + _PRUNE_PART_SUFFIX):
            digits = name[len(base) + len(_PRUNE_PART_SUFFIX) :]
            if digits.isascii() and digits.isdigit():
                return (base, int(digits))
            raise ValueError(
                f"malformed ld-prune part member {name!r}: expected "
                f"{base}.part-<digits>"
            )
    return None


class LdPruneResults:
    """Load an ``ld-prune`` output directory.

    Result files live under
    ``{output}/sample_set_id=<id>/chrom=<chrom>/{prune.in,prune.out,clusters.tsv}``,
    each optionally with a ``.part-<N>`` suffix. Run metadata is
    ``{output}/metadata/ld_prune_run__{run_id}.jsonl``.

    Two entry points with intentionally different scope:

    - :meth:`partitions` on a cumulative reader (opened through
      :meth:`from_path`; :meth:`from_run` delegates to :meth:`for_run` and
      is scoped) lists the directory and groups the
      members into complete triples — one record per ``(sample set,
      chromosome, part)``, with ``.claim`` markers, the metadata tree, and
      unrelated names ignored. An existing empty output root lists ``[]``;
      a missing local root keeps its storage-construction error (obstore)
      unchanged.
    - :meth:`for_run` — and :meth:`from_run`, which delegates to it — reads
      exactly the triples the run's persisted metadata envelope recorded,
      resolving them against the envelope's own ``output_root``, and never
      lists the directory. A run that recorded nothing (no sample sets,
      legacy envelopes without the receipt fields, or write-time-skipped
      chromosomes whose rows stay empty) reads as ``[]``, never as the
      directory; a partially populated triple is rejected.

    Example:
        >>> reader = LdPruneResults.from_path("gs://bucket/prune")  # listing
        >>> scoped = reader.for_run("run-42")  # this run's recorded triples
        >>> scoped.partitions()  # doctest: +SKIP
        [...]
    """

    _RUN_PREFIXES = ("ld_prune_run__",)

    def __init__(
        self,
        location: ResultLocation,
        *,
        run_id: str | None = None,
        metadata: MetadataAccessor[LdPruneRunMetadata] | None = None,
        storage: ResultStorage | None = None,
        recorded: tuple[LdPrunePartition, ...] | None = None,
    ) -> None:
        self._location = location
        self.output_path = location.output_path
        self.run_id = run_id
        # Scoped readers carry the storage resolved from the recorded
        # output root; the cumulative reader reuses the location's own.
        self._storage = storage if storage is not None else location.storage
        self._recorded = recorded
        self.metadata: MetadataAccessor[LdPruneRunMetadata] = (
            metadata
            if metadata is not None
            else MetadataAccessor(
                engine=JsonlMetadataEngine(
                    filesystem=location.filesystem,
                    root_path=location.root_prefix,
                    run_prefixes=self._RUN_PREFIXES,
                ),
                translator=LdPruneMetadataTranslator(),
            )
        )

    @property
    def filesystem(self) -> pyarrow.fs.FileSystem:
        """The PyArrow filesystem of the reader's storage.

        Cumulative readers carry the opened path's filesystem; scoped
        readers the recorded ``output_root``'s, so recorded paths open
        against the root they were resolved from.
        """
        return self._storage.filesystem

    @property
    def uri_prefix(self) -> str | None:
        """Scheme prefix of the reader's storage (``None`` for local)."""
        return self._storage.uri_prefix

    @classmethod
    def from_path(cls, path: str) -> Self:
        # The prune directory has no pairs schema. The location only needs a
        # filesystem, so the pairs IPC bytes are a stand-in schema.
        loc = result_location_from_path(path, schema_ipc=_ext.ld_pairs_schema_ipc())
        return cls(loc)

    def for_run(self, run_id: str) -> Self:
        """Read back exactly the triples this run recorded, from its envelope.

        The run's persisted metadata is the only source: one ``metadata.get``
        reads the record, and each sample set's ``per_chromosome`` rows carry
        the three output-relative receipts the run actually wrote. Rows whose
        receipts are all empty (write-time skips, legacy envelopes) record
        nothing; a partially populated row is rejected naming what it is
        missing. The receipts resolve against the envelope's own
        ``output_root`` — not the path this reader was opened through — and
        resolving them never opens the files or lists the directory. Returns
        a new reader carrying ``run_id`` and the originating metadata
        accessor; this reader is not mutated, so scoping can be repeated
        from any reader, scoped or cumulative.

        Args:
            run_id: The id of the run whose recorded triples to read, as the
                run's metadata envelope recorded it.

        Returns:
            A new run-scoped reader whose :meth:`partitions` returns the
            recorded triples, resolved against the recorded root.

        Raises:
            FileNotFoundError: If no metadata envelope exists for ``run_id``,
                or if the run's recorded local output root is missing or
                inaccessible.
            ValueError: If a recorded row is partially populated.
        """
        record = self.metadata.get(run_id)
        storage = _output_root_storage(record.output_root)
        recorded: list[LdPrunePartition] = []
        for sample_set in record.analysis_specific.sample_sets:
            for chrom, stats in sample_set.per_chromosome:
                receipts = (
                    stats.prune_in_path,
                    stats.prune_out_path,
                    stats.clusters_path,
                )
                if all(not receipt for receipt in receipts):
                    # Write-time skip or a legacy payload: nothing recorded.
                    continue
                if any(not receipt for receipt in receipts):
                    missing = ", ".join(
                        name
                        for name, receipt in zip(_PRUNE_MEMBER_NAMES, receipts)
                        if not receipt
                    )
                    raise ValueError(
                        f"ld-prune run {run_id!r} recorded a partial file set "
                        f"for sample set {sample_set.sample_set_id!r}, "
                        f"chromosome {chrom!r}: missing {missing}"
                    )
                recorded.append(
                    LdPrunePartition(
                        sample_set_id=sample_set.sample_set_id,
                        chrom=chrom,
                        prune_in=storage.resolve_output_relative(receipts[0]),
                        prune_out=storage.resolve_output_relative(receipts[1]),
                        clusters=storage.resolve_output_relative(receipts[2]),
                    )
                )
        return type(self)(
            self._location,
            run_id=run_id,
            metadata=self.metadata,
            storage=storage,
            recorded=tuple(recorded),
        )

    def partitions(self) -> list[LdPrunePartition]:
        """The complete prune file-set triples this reader covers.

        On a run-scoped reader (from :meth:`for_run`) this returns exactly
        the triples the run's envelope recorded, in recorded order — no
        directory discovery. On a cumulative reader it lists the output
        storage and groups ``sample_set_id=<id>/chrom=<chrom>/<name>`` keys
        into one record per complete triple: recognized names are the three
        base members, each optionally ``.part-<N>``. Records sort by
        lexicographic sample set and chromosome ids with the base triple
        first and numeric part order within a partition; partition values
        are preserved verbatim. Unrelated content — ``.claim`` markers, the
        ``metadata/`` and ``logs/`` trees, notes, non-prune names — is
        ignored, and an existing empty output root returns ``[]``.

        Returns:
            One :class:`~empiroar.results.records.ld_prune.LdPrunePartition`
            per complete file-set triple, in PyArrow filesystem paths.

        Raises:
            ValueError: If a recognized file set is missing a companion
                (naming the partition, part, and missing names), a member
                name is a recognized base with a malformed ``.part-``
                suffix, or one ``(sample set, chromosome, part)`` carries a
                duplicate member (e.g. ``part-1`` and ``part-01``).
        """
        if self._recorded is not None:
            return list(self._recorded)
        # (sample set id, chromosome, part index) -> member base -> key.
        members: dict[tuple[str, str, int], dict[str, str]] = {}
        for key in self._storage.iter_output_relative_paths():
            segments = key.split("/")
            if len(segments) != 3:
                continue
            sample_set_segment, chrom_segment, name = segments
            if not (
                sample_set_segment.startswith(_SAMPLE_SET_SEGMENT)
                and chrom_segment.startswith(_CHROM_SEGMENT)
            ):
                continue
            parsed = _parse_prune_member_name(name)
            if parsed is None:
                continue
            base, part = parsed
            sample_set_id = sample_set_segment[len(_SAMPLE_SET_SEGMENT) :]
            chrom = chrom_segment[len(_CHROM_SEGMENT) :]
            group = members.setdefault((sample_set_id, chrom, part), {})
            if base in group:
                part_label = "the base triple" if part < 0 else f"part-{part}"
                raise ValueError(
                    f"duplicate ld-prune member {base} for "
                    f"sample_set_id={sample_set_id}/chrom={chrom} at {part_label}"
                )
            group[base] = key
        ordered: list[tuple[str, str, int, LdPrunePartition]] = []
        for (sample_set_id, chrom, part), group in members.items():
            missing = [base for base in _PRUNE_MEMBER_NAMES if base not in group]
            if missing:
                part_label = "the base triple" if part < 0 else f"part-{part}"
                raise ValueError(
                    f"incomplete ld-prune file set for "
                    f"sample_set_id={sample_set_id}/chrom={chrom} at "
                    f"{part_label}: missing {', '.join(missing)}"
                )
            ordered.append(
                (
                    sample_set_id,
                    chrom,
                    part,
                    LdPrunePartition(
                        sample_set_id=sample_set_id,
                        chrom=chrom,
                        prune_in=self._storage.resolve_output_relative(
                            group["prune.in"]
                        ),
                        prune_out=self._storage.resolve_output_relative(
                            group["prune.out"]
                        ),
                        clusters=self._storage.resolve_output_relative(
                            group["clusters.tsv"]
                        ),
                    ),
                )
            )
        # Base triples sort ahead of every part (part index -1); ids sort
        # lexicographically, parts numerically.
        ordered.sort(key=lambda entry: (entry[0], entry[1], entry[2]))
        return [entry[3] for entry in ordered]

    @classmethod
    def from_run(
        cls,
        handle: _ext.RunHandle[_ext.LdPruneConfig, LdPruneResults],
    ) -> Self:
        """Read back exactly the triples this run wrote.

        The handle contributes only its tool identity, run id, and output
        path: the recorded triples are read from the run's persisted
        metadata envelope via :meth:`for_run`, never from the handle. A run
        that recorded nothing reads as ``[]`` rather than the shared output
        directory.

        Raises:
            FileNotFoundError: If no metadata envelope exists for the run id.
        """
        _require_run_tool(handle, _ext.LdPruneConfig.tool(), cls)
        return cls.from_path(handle.output_path).for_run(handle.run_id)


@experimental(reason="sidecar reader for experimental gwas-filter; no row reader in v1")
class GwasFilterResults:
    """Load the sidecar of an ``experimental gwas-filter`` run.

    **A prototype reader.** The payload and this class may change without a
    deprecation cycle. This class opens
    ``{output}/metadata/gwas_filter_run__{run_id}.jsonl`` and exposes it
    through ``metadata.get``. It does not read the tree. ``result_kind`` on
    the payload says whether that tree is GWAS parquet (``p_value``) or meta
    parquet (``meta_p_value``).
    """

    _RUN_PREFIXES = ("gwas_filter_run__",)

    def __init__(self, location: ResultLocation) -> None:
        self.output_path = location.output_path
        self.metadata: MetadataAccessor[GwasFilterRunMetadata] = MetadataAccessor(
            engine=JsonlMetadataEngine(
                filesystem=location.filesystem,
                root_path=location.root_prefix,
                run_prefixes=self._RUN_PREFIXES,
            ),
            translator=GwasFilterMetadataTranslator(),
        )

    @classmethod
    def from_path(cls, path: str) -> Self:
        loc = result_location_from_path(path, schema_ipc=_ext.ld_pairs_schema_ipc())
        return cls(loc)

    @classmethod
    def from_run(cls, handle: _ext.RunHandle[_ext.GwasFilterConfig, None]) -> Self:
        _require_run_tool(handle, _ext.GwasFilterConfig.tool(), cls)
        return cls.from_path(handle.output_path)


# Same charset as empiroar_storage::partition_encoding::is_allowed_char.
# A sample-set id is a Hive partition value, so the wide view must accept
# every id the writer stored (EUR-1, AFR.AMR, 1KG_EUR).
_SAMPLE_SET_COLUMN_ID = re.compile(r"^[A-Za-z0-9._-]+$")


@experimental(reason="sidecar and table reader for experimental finemap-susiex")
class SusiexResults:
    """Load the sidecar and tables of an ``experimental finemap-susiex`` run.

    **A prototype reader.** The payload and this class may change without a
    deprecation cycle. The sidecar is
    ``{output}/metadata/finemap_susiex_run__{run_id}.jsonl``. Each table is a
    ``{output}/<table>/phenotype_id=<id>/`` parquet tree:

    - ``credible_sets``: one row per credible set (SuSiEx ``.summary``). The
      per-sample-set columns (post-hoc probability that the effect is causal
      there, the set's smallest p-value there, and the lead variant's GWAS
      beta, SE, p-value and ALT frequency there) are lists aligned to
      ``sample_set_ids``; ``credible_sets(wide=True)`` spreads them into one
      column per sample set.
    - ``cs_variants``: one row per credible-set member and sample set: in-set
      and overall PIP (SuSiEx ``.cs``), that sample set's GWAS beta, SE,
      p-value, model z and N, its ALT frequency, MAF and minor-allele count,
      and the member's log Bayes factor there.
    - ``variant_ancestry``: the same per-sample-set columns, with the overall
      PIP, for every variant the model saw.
    - ``variant_ancestry_lbf``: per-variant, per-sample-set log Bayes factors
      for every variant in every credible set's region (SuSiEx ``.snp``, long).
    """

    _RUN_PREFIXES = ("finemap_susiex_run__",)
    TABLES = (
        "credible_sets",
        "cs_variants",
        "variant_ancestry",
        "variant_ancestry_lbf",
    )

    def __init__(self, location: ResultLocation) -> None:
        self.output_path = location.output_path
        self.metadata: MetadataAccessor[SusiexRunMetadata] = MetadataAccessor(
            engine=JsonlMetadataEngine(
                filesystem=location.filesystem,
                root_path=location.root_prefix,
                run_prefixes=self._RUN_PREFIXES,
            ),
            translator=SusiexMetadataTranslator(),
        )
        self._filesystem = location.filesystem
        self._root = location.root_prefix

    @classmethod
    def from_path(cls, path: str) -> Self:
        loc = result_location_from_path(
            path, schema_ipc=_ext.finemap_susiex_schema_ipc("credible_sets")
        )
        return cls(loc)

    @classmethod
    def from_run(
        cls, handle: _ext.RunHandle[_ext.FinemapSusiexConfig, SusiexResults]
    ) -> Self:
        _require_run_tool(handle, _ext.FinemapSusiexConfig.tool(), cls)
        return cls.from_path(handle.output_path)

    def table(self, name: str) -> pyarrow.Table:
        """Read one output table, with its ``phenotype_id`` partition column.

        A table no region wrote rows into reads as an empty table with the
        writer's schema.
        """
        import pyarrow.dataset as ds

        if name not in self.TABLES:
            raise ValueError(f"unknown table {name!r}; expected one of {self.TABLES}")
        schema = ipc_bytes_to_schema(_ext.finemap_susiex_schema_ipc(name))
        root = f"{self._root.rstrip('/')}/{name}"
        info = self._filesystem.get_file_info(root)
        if info.type == pyarrow.fs.FileType.NotFound:
            return schema.empty_table()
        dataset = ds.dataset(
            root,
            schema=schema,
            format="parquet",
            filesystem=self._filesystem,
            partitioning=ds.partitioning(
                pyarrow.schema([schema.field("phenotype_id")]), flavor="hive"
            ),
        )
        return dataset.to_table()

    _ANCESTRY_LIST_COLUMNS = (
        "posthoc_prob",
        "ancestry_min_p_value",
        "lead_beta",
        "lead_standard_error",
        "lead_p_value",
        "lead_aaf",
    )

    def credible_sets(self, *, wide: bool = False) -> pyarrow.Table:
        """Read ``credible_sets``.

        With ``wide=True`` each per-sample-set list column becomes one column
        per sample set (``posthoc_prob_EUR``, ``lead_beta_AFR``, ...), null
        where a row's run had no such sample set.
        """
        table = self.table("credible_sets")
        if not wide:
            return table
        rows: list[list[str]] = [
            row or [] for row in table.column("sample_set_ids").to_pylist()
        ]
        ids = list(dict.fromkeys(i for row in rows for i in row))
        for sid in ids:
            if not _SAMPLE_SET_COLUMN_ID.fullmatch(sid):
                raise ValueError(
                    f"sample set id {sid!r} is not a legal column-name fragment"
                )
        positions = [{sid: k for k, sid in enumerate(row)} for row in rows]
        for name in self._ANCESTRY_LIST_COLUMNS:
            values: list[list[float | None]] = [
                v or [] for v in table.column(name).to_pylist()
            ]
            for sid in ids:
                column: list[float | None] = []
                for vals, pos in zip(values, positions):
                    index = pos.get(sid)
                    column.append(
                        vals[index] if index is not None and index < len(vals) else None
                    )
                table = table.append_column(
                    f"{name}_{sid}", pyarrow.array(column, pyarrow.float64())
                )
        return table.drop_columns(["sample_set_ids", *self._ANCESTRY_LIST_COLUMNS])

    def cs_variants(self) -> pyarrow.Table:
        return self.table("cs_variants")

    def variant_ancestry(self) -> pyarrow.Table:
        return self.table("variant_ancestry")

    def variant_ancestry_lbf(self) -> pyarrow.Table:
        return self.table("variant_ancestry_lbf")


@experimental(reason="sidecar and manifest reader for experimental multicombo")
class MulticomboResults:
    """Load the sidecar and manifest of an ``experimental multicombo`` run.

    **A prototype reader.** The payload and this class may change without a
    deprecation cycle. The sidecar is
    ``{output}/metadata/multicombo_run__{run_id}.jsonl``, exposed through
    ``metadata.get``. The manifest is
    ``{output}/_empiroar/multicombo_manifest.parquet``: one row per combo in
    the JSONL, skipped combos included. The composite dataset at
    ``{output}`` is read with ``RoarDataset``.
    """

    _RUN_PREFIXES = ("multicombo_run__",)
    _MANIFEST = "_empiroar/multicombo_manifest.parquet"

    def __init__(self, location: ResultLocation) -> None:
        self.output_path = location.output_path
        self.metadata: MetadataAccessor[MulticomboRunMetadata] = MetadataAccessor(
            engine=JsonlMetadataEngine(
                filesystem=location.filesystem,
                root_path=location.root_prefix,
                run_prefixes=self._RUN_PREFIXES,
            ),
            translator=MulticomboMetadataTranslator(),
        )
        self._filesystem = location.filesystem
        self._manifest_path = location.storage.resolve_output_relative(self._MANIFEST)

    def manifest(self) -> pyarrow.dataset.Dataset:
        """The manifest as a lazy ``pyarrow`` dataset; nothing is read yet.

        Filter or project before materializing, e.g.
        ``manifest().to_table(filter=pc.field("status") == "skipped")``.

        Raises:
            FileNotFoundError: If the output holds no manifest.
        """
        return pyarrow.dataset.dataset(
            self._manifest_path, format="parquet", filesystem=self._filesystem
        )

    def manifest_records(self) -> Iterator[MulticomboManifestRecord]:
        """Stream the manifest as typed rows, in JSONL order."""
        for batch in self.manifest().to_batches():
            for row in batch.to_pylist():
                yield MulticomboManifestRecord.from_row(row)

    @classmethod
    def from_path(cls, path: str) -> Self:
        loc = result_location_from_path(path, schema_ipc=_ext.ld_pairs_schema_ipc())
        return cls(loc)

    @classmethod
    def from_run(
        cls, handle: _ext.RunHandle[_ext.MulticomboConfig, RoarDataset]
    ) -> Self:
        _require_run_tool(handle, _ext.MulticomboConfig.tool(), cls)
        return cls.from_path(handle.output_path)


class PcaResults:
    """Load a ``pca`` output directory.

    Scores and loadings stay in their parquet tables. Run metadata is
    ``{output}/metadata/pca_run__{run_id}.jsonl``.
    """

    _RUN_PREFIXES = ("pca_run__",)

    def __init__(self, location: ResultLocation) -> None:
        self.output_path = location.output_path
        self.metadata: MetadataAccessor[PcaRunMetadata] = MetadataAccessor(
            engine=JsonlMetadataEngine(
                filesystem=location.filesystem,
                root_path=location.root_prefix,
                run_prefixes=self._RUN_PREFIXES,
            ),
            translator=PcaMetadataTranslator(),
        )

    @classmethod
    def from_path(cls, path: str) -> Self:
        loc = result_location_from_path(path, schema_ipc=_ext.ld_pairs_schema_ipc())
        return cls(loc)

    @classmethod
    def from_run(cls, handle: _ext.RunHandle[_ext.PcaConfig, None]) -> Self:
        _require_run_tool(handle, _ext.PcaConfig.tool(), cls)
        return cls.from_path(handle.output_path)


class PcaProjectResults:
    """Load a ``pca-project`` output directory.

    Projected scores stay in their parquet table. Run metadata is
    ``{output}/metadata/pca_project_run__{run_id}.jsonl``.
    """

    _RUN_PREFIXES = ("pca_project_run__",)

    def __init__(self, location: ResultLocation) -> None:
        self.output_path = location.output_path
        self.metadata: MetadataAccessor[PcaProjectRunMetadata] = MetadataAccessor(
            engine=JsonlMetadataEngine(
                filesystem=location.filesystem,
                root_path=location.root_prefix,
                run_prefixes=self._RUN_PREFIXES,
            ),
            translator=PcaProjectMetadataTranslator(),
        )

    @classmethod
    def from_path(cls, path: str) -> Self:
        loc = result_location_from_path(path, schema_ipc=_ext.ld_pairs_schema_ipc())
        return cls(loc)

    @classmethod
    def from_run(cls, handle: _ext.RunHandle[_ext.ProjectionConfig, None]) -> Self:
        _require_run_tool(handle, _ext.ProjectionConfig.tool(), cls)
        return cls.from_path(handle.output_path)


class VariantQcResults:
    """Load a ``variant-qc`` output directory.

    Per-variant metrics are Hive-partitioned at
    ``sample_set_id=<id>/chrom=<chrom>/part-<n>.parquet``. ``sample_set_id``
    and ``chrom`` are reconstructed from the path. Run metadata is
    ``{output}/metadata/variant_qc_run__{run_id}.jsonl``.
    """

    _RUN_PREFIXES = ("variant_qc_run__",)

    def __init__(
        self,
        table: ResultLocation,
        root: ResultLocation,
    ) -> None:
        self.output_path = root.output_path
        self.results = ResultsAccessor(
            engine=ArrowParquetResultsEngine(
                storage=table.storage,
                schema=table.schema,
            ),
            translator=VariantQcRecordTranslator(table.schema),
        )
        self.metadata: MetadataAccessor[VariantQcRunMetadata] = MetadataAccessor(
            engine=JsonlMetadataEngine(
                filesystem=root.filesystem,
                root_path=root.root_prefix,
                run_prefixes=self._RUN_PREFIXES,
            ),
            translator=VariantQcMetadataTranslator(),
        )

    @classmethod
    def from_path(cls, path: str) -> Self:
        location = result_location_from_path(
            path, schema_ipc=_ext.variant_qc_results_schema_ipc()
        )
        return cls(location, location)

    @classmethod
    def from_run(
        cls, handle: _ext.RunHandle[_ext.VariantQcConfig, VariantQcResults]
    ) -> Self:
        """Open the output of a completed ``variant-qc`` run handle."""
        _require_run_tool(handle, _ext.VariantQcConfig.tool(), cls)
        return cls.from_path(handle.output_path)


class SampleQcResults:
    """Load a ``sample-qc`` output directory.

    Per-sample metrics are Hive-partitioned at
    ``sample_set_id=<id>/part-<n>.parquet``; ``sample_set_id`` is
    reconstructed from the path. Run metadata is
    ``{output}/metadata/sample_qc_run__{run_id}.jsonl``.
    """

    _RUN_PREFIXES = ("sample_qc_run__",)

    def __init__(
        self,
        table: ResultLocation,
        root: ResultLocation,
    ) -> None:
        self.output_path = root.output_path
        self.results = ResultsAccessor(
            engine=ArrowParquetResultsEngine(
                storage=table.storage,
                schema=table.schema,
            ),
            translator=SampleQcRecordTranslator(table.schema),
        )
        self.metadata: MetadataAccessor[SampleQcRunMetadata] = MetadataAccessor(
            engine=JsonlMetadataEngine(
                filesystem=root.filesystem,
                root_path=root.root_prefix,
                run_prefixes=self._RUN_PREFIXES,
            ),
            translator=SampleQcMetadataTranslator(),
        )

    @classmethod
    def from_path(cls, path: str) -> Self:
        location = result_location_from_path(
            path, schema_ipc=_ext.sample_qc_results_schema_ipc()
        )
        return cls(location, location)

    @classmethod
    def from_run(
        cls, handle: _ext.RunHandle[_ext.SampleQcConfig, SampleQcResults]
    ) -> SampleQcResults:
        """Open the run a native ``SampleQcConfig(...).run()`` handle describes.

        Validated and delegated as :meth:`GwasResults.from_run` does.
        """
        _require_run_tool(handle, _ext.SampleQcConfig.tool(), cls)
        return open_results(handle.tool, handle.output_path)


class GwasConditionalResults:
    """Load a ``gwas-conditional`` output directory.

    Region summaries stay in their TSV and parquet files. Run metadata is
    ``{output}/metadata/gwas_conditional_run__{run_id}.jsonl``, distinct from
    the GWAS sidecar and from ``gwas-conditional-loci``.
    """

    _RUN_PREFIXES = ("gwas_conditional_run__",)

    def __init__(self, location: ResultLocation) -> None:
        self.output_path = location.output_path
        self.metadata: MetadataAccessor[GwasConditionalRunMetadata] = MetadataAccessor(
            engine=JsonlMetadataEngine(
                filesystem=location.filesystem,
                root_path=location.root_prefix,
                run_prefixes=self._RUN_PREFIXES,
            ),
            translator=GwasConditionalMetadataTranslator(),
        )

    @classmethod
    def from_path(cls, path: str) -> Self:
        loc = result_location_from_path(path, schema_ipc=_ext.ld_pairs_schema_ipc())
        return cls(loc)

    @classmethod
    def from_run(cls, handle: ConditionalRunHandle) -> Self:
        return cls.from_path(handle.output_path)


class GrmResults:
    """Load a ``grm`` output directory.

    Matrix files stay under ``grm/``. Run metadata is
    ``{output}/metadata/grm_run__{run_id}.jsonl``.
    """

    _RUN_PREFIXES = ("grm_run__",)

    def __init__(self, location: ResultLocation) -> None:
        self.output_path = location.output_path
        self.metadata: MetadataAccessor[GrmRunMetadata] = MetadataAccessor(
            engine=JsonlMetadataEngine(
                filesystem=location.filesystem,
                root_path=location.root_prefix,
                run_prefixes=self._RUN_PREFIXES,
            ),
            translator=GrmMetadataTranslator(),
        )

    @classmethod
    def from_path(cls, path: str) -> Self:
        loc = result_location_from_path(path, schema_ipc=_ext.ld_pairs_schema_ipc())
        return cls(loc)

    @classmethod
    def from_run(cls, handle: _ext.RunHandle[_ext.GrmConfig, None]) -> Self:
        _require_run_tool(handle, _ext.GrmConfig.tool(), cls)
        return cls.from_path(handle.output_path)


class LdClumpResults:
    """Load the per-unit clump parquet produced by ``empiroar ld-clump``.

    Two entry points with intentionally different scope:

    - :meth:`for_run` — and :meth:`from_run`, which delegates to it — reads
      back exactly the units a single run wrote, using the parquet paths the
      run's persisted metadata envelope recorded on each unit. At scale many
      runs share one output directory (one ``clumps.parquet`` per
      ``(sample_set, phenotype)`` unit, accumulated like GWAS), so globbing
      the directory would fold in other runs' units; the scoped reader avoids
      that by reading only the recorded files. A run that recorded no paths
      — an empty p-value source, skipped units, or envelopes from before
      paths were recorded — reads as an empty dataset, never as the
      directory.
    - :meth:`from_path` reads every ``clumps.parquet`` under a directory (the
      cumulative dataset), for standalone loading without a run id.

    Run metadata is the envelope at
    ``{output}/metadata/ld_clump_run__{run_id}.jsonl``. ``for_run`` resolves
    the recorded paths against the envelope's own ``output_root``, so the
    persisted root — not the path the reader was opened through, which may be
    an alias — is authoritative for finding a run's files, and that root must
    remain accessible. The originating metadata accessor is retained on the
    scoped reader, so opening metadata through an alias keeps that access
    path, and repeated ``for_run`` calls re-scope afresh from metadata rather
    than intersecting with a previous run's files.

    Example:
        >>> reader = LdClumpResults.from_path("gs://bucket/clumps")  # cumulative
        >>> scoped = reader.for_run("run-42")  # this run's recorded units
        >>> scoped.results.count_rows()
        3
    """

    _RUN_PREFIXES = ("ld_clump_run__",)

    @classmethod
    def _schema_ipc_bytes(cls) -> bytes:
        return _ext.ld_clump_schema_ipc()

    @classmethod
    def get_schema(cls) -> pyarrow.Schema:
        return ipc_bytes_to_schema(cls._schema_ipc_bytes())

    def __init__(
        self,
        location: ResultLocation,
        *,
        results_engine: ResultsEngine | None = None,
        run_id: str | None = None,
    ) -> None:
        engine = (
            results_engine
            if results_engine is not None
            else LdParquetEngine(storage=location.storage, schema=location.schema)
        )
        self._location = location
        self.output_path = location.output_path
        self.run_id = run_id
        self.metadata: MetadataAccessor[LdClumpRunMetadata] = MetadataAccessor(
            engine=JsonlMetadataEngine(
                filesystem=location.filesystem,
                root_path=location.root_prefix,
                run_prefixes=self._RUN_PREFIXES,
            ),
            translator=LdClumpMetadataTranslator(),
        )
        self.results: ResultsAccessor[LdClumpRecord] = ResultsAccessor(
            engine=engine,
            translator=LdClumpRecordTranslator(location.schema),
        )

    @classmethod
    def from_path(cls, path: str) -> Self:
        loc = result_location_from_path(path, schema_ipc=cls._schema_ipc_bytes())
        return cls(loc)

    def for_run(self, run_id: str) -> Self:
        """Read back exactly the units this run recorded, from its envelope.

        The run's persisted metadata is the only source of the file list:
        non-empty ``analysis_specific.units[].parquet_path`` values are
        collected in recorded order (exact duplicates collapse), resolved
        against the envelope's ``output_root``, and handed to the engine as
        an explicit file tuple — empty when the run recorded nothing, which
        reads as a schema-correct empty dataset. The directory is never
        globbed for a scoped read, so units other runs wrote into the same
        shared output stay out. Returns a new reader carrying ``run_id``;
        this reader is not mutated, so scoping can be repeated and refined
        from any reader, scoped or cumulative.

        Args:
            run_id: The id of the run whose recorded units to read, as the
                run's metadata envelope recorded it.

        Returns:
            A new run-scoped reader; its metadata accessor is the originating
            one, and its result storage is rooted at the recorded
            ``output_root``.

        Raises:
            FileNotFoundError: If no metadata envelope exists for ``run_id``,
                or if the run's recorded local output root is missing or
                inaccessible.
        """
        record = self.metadata.get(run_id)
        recorded: list[str] = []
        seen: set[str] = set()
        for unit in record.analysis_specific.units:
            rel = unit.parquet_path
            if rel and rel not in seen:
                seen.add(rel)
                recorded.append(rel)
        # The envelope's own output_root is authoritative for resolving the
        # recorded output-relative paths — deliberately not the path this
        # reader was opened through, which may be an alias. The shared
        # helper gives a vanished local root a clear FileNotFoundError
        # instead of obstore's construction error.
        storage = _output_root_storage(record.output_root)
        files = tuple(storage.resolve_output_relative(rel) for rel in recorded)
        engine = LdParquetEngine(
            storage=storage, schema=self._location.schema, explicit_files=files
        )
        scoped = type(self)(self._location, results_engine=engine, run_id=run_id)
        # __init__ rebuilds a default accessor from the location; keeping the
        # originating accessor object preserves any custom or injected
        # metadata source, so it also supplies future re-scoping from this
        # reader instead of being silently replaced by a same-path rebuild.
        scoped.metadata = self.metadata
        return scoped

    @classmethod
    def from_run(
        cls,
        handle: _ext.RunHandle[_ext.LdClumpConfig, LdClumpResults],
    ) -> Self:
        """Read back exactly the units this run wrote.

        The handle contributes only its tool identity, run id, and output
        path: the recorded parquet paths are read from the run's persisted
        metadata envelope via :meth:`for_run`, never from the handle. A run
        that recorded no paths reads as an empty dataset rather than the
        shared output directory.

        Raises:
            FileNotFoundError: If no metadata envelope exists for the run id.
        """
        _require_run_tool(handle, _ext.LdClumpConfig.tool(), cls)
        return cls.from_path(handle.output_path).for_run(handle.run_id)


# The tools that write roar datasets share this one typed reader: convert,
# variant-filter, sample, burden, and experimental multicombo.
# Held as the tool descriptors themselves so membership is checked by tool
# identity — the same identity ``Tool`` equality and the ``open_results``
# table key on — and a future
# roar-writing tool fails ``from_run``'s check loudly here rather than being
# silently accepted (or silently excluded from the table).
_ROAR_TOOLS = frozenset(
    {
        _ext.ConvertConfig.tool(),
        _ext.VariantFilterConfig.tool(),
        _ext.SampleConfig.tool(),
        _ext.BurdenConfig.tool(),
        _ext.MulticomboConfig.tool(),
    }
)


class RoarDataset:
    """Open a ROAR dataset for variant, summary and log reads or tool chaining.

    ``summary`` is the dataset's own ``metadata.json``. It is not run metadata:
    the ``metadata`` attribute that every other reader uses for run-level
    envelopes is reserved for that role on this one too.

    Example:
        >>> dataset = RoarDataset.from_path("/path/to/data.roar")
        >>> summary = dataset.summary  # None when metadata.json is absent
        >>> count = dataset.variants.count_rows()
    """

    # Bound by `open_results` when the reader is opened knowing its run;
    # `from_path` leaves the all-None default.
    _run_identity: _RunIdentity = _NO_RUN_IDENTITY

    def __init__(self, output_path: str) -> None:
        """Bind accessors without reading the dataset.

        Args:
            output_path: Local path, S3 URI or GCS URI to the ROAR root.
        """
        self.output_path = output_path
        self._source = RoarDatasetSource(output_path)
        self.variants = RoarVariantsAccessor(self._source)

    @property
    def summary(self) -> RoarDatasetSummary | None:
        """The dataset's ``metadata.json`` summary, read once and then cached.

        The summary describes the dataset as a whole (sample IDs, per-chromosome
        file mappings, entity count, writer provenance). It is not a run
        envelope: use ``metadata`` for those.

        Returns:
            The parsed summary, or ``None`` when the dataset root or its
            ``metadata.json`` does not exist, as for a path-only reader opened
            on a run that wrote no output. An absent summary is re-checked on
            each access.

        Raises:
            ValueError: ``metadata.json`` exists but is malformed.
        """
        return self._source.summary()

    @cached_property
    def logs(self) -> LogsAccessor:
        """Access the dataset's ``logs/`` directory, when present."""
        try:
            storage = self._source.storage
        except FileNotFoundError:
            # A path-only reader can represent a run that did not write any
            # outputs. Its log listing is empty as well.
            return LogsAccessor(
                FilesystemLogsEngine(pyarrow.fs.LocalFileSystem(), self.output_path)
            )
        return LogsAccessor(
            FilesystemLogsEngine(
                storage.filesystem, storage.root_prefix, storage.uri_prefix
            )
        )

    def __empiroar_input__(self) -> InputRef:
        """Stand in for ``self.output_path`` on a downstream tool config.

        Returns:
            The input reference (see :mod:`empiroar.core.inputs`): this
            reader's fixed kind, its output path, and the run identity it
            was opened with — all-``None`` identity fields for a bare-path
            open.
        """
        return self._run_identity.input_ref(kind="RoarDataset", path=self.output_path)

    @classmethod
    def from_path(cls, path: str) -> Self:
        """Open a ROAR dataset without requiring ``metadata.json``.

        Args:
            path: Local path, S3 URI or GCS URI to the ROAR root.
        """
        return cls(output_path=path)

    @classmethod
    def from_run(
        cls,
        handle: (
            _ext.RunHandle[_ext.ConvertConfig, RoarDataset]
            | _ext.RunHandle[_ext.VariantFilterConfig, RoarDataset]
            | _ext.RunHandle[_ext.SampleConfig, RoarDataset]
            | _ext.RunHandle[_ext.BurdenConfig, RoarDataset]
            | _ext.RunHandle[_ext.MulticomboConfig, RoarDataset]
        ),
    ) -> RoarDataset:
        """Open the roar dataset a native roar-tool run wrote.

        Five tools write roar datasets — convert, variant-filter, sample,
        burden, experimental multicombo — and they share this one reader, so a handle from any of them
        opens its run's dataset. The reader is resolved through
        :func:`open_results`, the single tool-to-reader table, so this factory
        and the table cannot disagree about which tools feed
        :class:`RoarDataset`. The handle's run id is threaded through, so the
        reader's ``__empiroar_input__`` names the native run that produced it.
        The return is the concrete reader (not ``Self``):
        the table, not ``cls``, constructs it.

        Args:
            handle: Native handle from a tool run that wrote a ROAR dataset.

        Raises:
            ValueError: If the handle is a convert *export* run (a ``to``
                destination other than roar): its artifacts have no typed reader,
                and this class must not stand in for them.
        """
        _require_run_tool(handle, _ROAR_TOOLS, cls)
        # Convert export guard, mirroring the workflows one
        # (`_is_convert_export`): the roar tool set above admits convert, and
        # a convert run writing anything besides a roar dataset — `to` other
        # than "roar" — wrote artifacts this reader cannot represent. The
        # ConvertConfig has no `to_plink` flag, so `to`
        # alone names the destination (historical recorded metadata keeps its
        # own raw-dict check in the workflows package). `handle.config` is the
        # exact config the run consumed, so it is a ConvertConfig exactly when
        # the tool identity is convert.
        config = handle.config
        if isinstance(config, _ext.ConvertConfig) and config.to != "roar":
            raise ValueError(
                "Convert export runs have no typed reader; "
                "RoarDataset.from_run only opens ROAR output. "
                "Read export artifacts directly from handle.output_path."
            )
        return open_results(handle.tool, handle.output_path, run_id=handle.run_id)


# Every generated config class carries a ``Tool`` descriptor whose stub-only
# reader parameter ``R`` names the typed reader that tool's output feeds —
# ``GwasConfig.tool()`` is ``Tool[GwasConfig, GwasResults]``, ``PcaConfig.tool()``
# is ``Tool[PcaConfig, None]``. The extension cannot know the readers (they live
# on the ``results`` side of the ``results -> core`` layering, and a Rust pyclass
# cannot hold Python reader state), so the binding lands here: a closed,
# module-level table from tool name to reader factory.
#
# The table is closed by construction and guarded twice:
#
# - ``python/empiroar/tests/test_tool_readers.py`` parses the generated
#   ``_empiroar.pyi`` with ``ast`` and compares every ``Tool[Config, Reader]``
#   binding to the table, so codegen drift fails a test rather than a
#   caller;
# - ``empiroar.results._typing`` pins the same bindings for call sites with
#   pyright ``assert_type``.
#
# Because both guards key off the same xtask table, a new generated tool
# without a table entry fails the alignment tests and makes ``open_results``
# raise ``ValueError`` at runtime rather than guessing a reader.
#
# One entry per generated tool, keyed by the unique `Tool.name` (the clap token
# of its subcommand; `tool_by_name` uses the same key). A classmethod factory
# opens the reader from the run's output path; `None` is the reader-less
# binding — the stub writes `R = None` for those tools, and `open_results`
# returns `None` for them rather than pretending a reader exists.
_TOOL_READERS: dict[str, Callable[[str], object] | None] = {
    "gwas": GwasResults.from_path,
    "wgr": WgrResults.from_path,
    "meta": MetaResults.from_path,
    "pheno-assoc": PhenoAssocResults.from_path,
    # Pairwise MR writes each table into its own subdirectory of the run root
    # and the metadata sidecar beside them, so only the run-root constructor
    # finds both; `path` is the run root, i.e. what the config's `--output`
    # was given (`MrResults.from_run` preserves the same handling).
    "mr": MrResults.from_run_root,
    # Reader-less: v1 writes a rewritten GWAS tree and a sidecar, with no
    # typed results class. The stub binds R = None.
    "gwas-filter": None,
    # Reader-less until the Hail engine lands. The stub binds R = None.
    "hail-filter": None,
    "finemap-susiex": SusiexResults.from_path,
    "ld": LdPairsResults.from_path,
    # A path-only open lists the cumulative prune directory; the per-run
    # view that reads only the triples a run's metadata envelope recorded
    # stays on `LdPruneResults.for_run` (`from_run` delegates to it).
    "ld-prune": LdPruneResults.from_path,
    # A path-only open reads the cumulative clumps directory; the per-run
    # view that reads only the parquet files a run's metadata envelope
    # recorded stays on `LdClumpResults.for_run` (`from_run` delegates to it).
    "ld-clump": LdClumpResults.from_path,
    "variant-qc": VariantQcResults.from_path,
    # The tools that write roar datasets share the one typed reader.
    # `RoarDataset.from_run` checks that same tool set
    # before delegating here.
    "convert": RoarDataset.from_path,
    "variant-filter": RoarDataset.from_path,
    "sample": RoarDataset.from_path,
    "burden": RoarDataset.from_path,
    "multicombo": RoarDataset.from_path,
    "sample-qc": SampleQcResults.from_path,
    # Reader-less tools: they write parquet with no typed reader
    # surface; the stubs bind R = None for exactly these.
    "pca": None,
    "pca-project": None,
    "grm": None,
    "king": None,
}

R = TypeVar("R")

# The readers that implement `__empiroar_input__` (the input-reference
# protocol, empiroar.core.inputs): exactly the classes `open_results` binds
# run identity onto. Membership is a deliberate v1 set — a reader joins it
# only with the closed decision that also adds it to the xtask reader-input
# table — which is why it is spelled out here rather than discovered.
_INPUT_READERS = (GwasResults, WgrResults, RoarDataset)


def open_results(
    tool: Tool[Any, R],
    path: str,
    *,
    run_id: str | None = None,
    workflow_run_id: str | None = None,
) -> R:
    """Open the typed results reader a tool's run wrote at ``path``.

    The reader is a property of the tool, resolved from a closed name-to-reader
    table rather than chosen by the caller: passing a GWAS tool opens a
    :class:`~empiroar.results.GwasResults`, any of the four roar-writing tools
    (convert, variant-filter, sample, burden) opens a
    :class:`~empiroar.results.RoarDataset`, ``ld-prune`` opens the cumulative
    :class:`~empiroar.results.LdPruneResults`, and a reader-less tool (pca,
    pca-project, grm, king) yields ``None`` — its ``R`` binding —
    rather than a reader that does not exist. Reader opening is independent of
    run completion, as the path-based readers always have been.

    This is also the single point a reader's run identity is bound: the three
    readers that implement the input-reference protocol record the identity
    these keywords name, and every other reader ignores it. ``from_run``
    passes the native run id; a workflows ``get_results()`` adds the workflow
    run id through the same keywords.

    Args:
        tool: The tool descriptor of the run that wrote the output, as obtained
            from ``Config.tool()`` or ``tool_by_name``. The stub parameter
            ``R`` is solved from it, so the return type is that tool's reader.
        path: The run's output path — ``Tool.output_path(config)`` or the
            handle's recorded output path. For pairwise MR this is the run
            *root* (the CLI's ``--output``), under which the ``mr_results``
            table and the metadata sidecar live.
        run_id: The native run id the output belongs to (``RunHandle.run_id``
            or a workflow step's recorded run id), or ``None`` when unknown.
            Recorded on the returned reader's ``__empiroar_input__``.
        workflow_run_id: The workflows run id when a ``ToolRun`` opened this
            reader, else ``None``. Recorded the same way.

    Returns:
        The reader bound to the tool, or ``None`` for a reader-less tool.

    Raises:
        TypeError: If ``tool`` is not an empiroar ``Tool`` descriptor.
        ValueError: If the tool's name has no entry in the reader table —
            the extension and the table have drifted, and a reader must not
            be guessed.

    Example:
        >>> tool = GwasConfig.tool()
        >>> results = open_results(tool, "gs://bucket/gwas-run")  # GwasResults
        >>> roar = open_results(ConvertConfig.tool(), "gs://bucket/dataset")
    """
    if not isinstance(tool, Tool):
        raise TypeError(
            f"open_results expects an empiroar.core.Tool, got {type(tool).__name__!r}"
        )
    try:
        open_reader = _TOOL_READERS[tool.name]
    except KeyError:
        # Fail closed on drift between the extension and this table (a new
        # generated tool without an entry): never guess a reader by name shape.
        raise ValueError(
            f"no results reader is registered for tool {tool.name!r}; "
            f"known tools: {', '.join(sorted(_TOOL_READERS))}"
        ) from None
    if open_reader is None:
        # Reader-less binding: the stub writes R = None for this tool, so R
        # solves to None at every such call site (pinned in _typing.py). The
        # cast is the closed-table trust boundary the alignment test guards.
        return cast(R, None)
    reader = open_reader(path)
    if isinstance(reader, _INPUT_READERS):
        # The single binding point for run identity: `from_run`, workflows
        # `get_results()`, and session reopens all open through here, so a
        # reader's `__empiroar_input__` reports exactly the identity this
        # call was told. Readers outside the input-protocol set keep no
        # identity and pass through untouched.
        reader._run_identity = _RunIdentity(
            tool=tool.name, run_id=run_id, workflow_run_id=workflow_run_id
        )
    # The factory keyed by tool.name is the reader the stub binds as that
    # tool's R; the ast alignment test enforces the correspondence, so the
    # cast is the table's trust boundary rather than an unchecked assumption.
    return cast(R, reader)

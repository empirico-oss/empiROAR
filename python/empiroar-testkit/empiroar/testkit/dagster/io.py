"""Reference IO manager: handle + provenance, tool writes bytes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import PrivateAttr

import dagster as dg
from dagster import ConfigurableIOManager, InputContext, OutputContext

from empiroar.testkit.core.checks.base import OutputReader
from empiroar.testkit.core.interfaces import (
    MetricRecord,
    OutputHandle,
    OutputHandleRecord,
)
from empiroar.testkit.core.readers import DEFAULT_READERS, ReaderFactory, get_reader
from empiroar.testkit.core.run_metadata import (
    run_metadata_accessor,
    select_run_metadata_records,
    write_tool_runs_marker,
)
from empiroar.testkit.core.run_metrics import (
    AggregatedRunMetrics,
    aggregate_run_metrics,
)
from empiroar.testkit.dagster.addressing import OutputAddressing
from empiroar.testkit.dagster.history import DeltaHistoryStore

OUTPUT_TYPE_METADATA_KEY = "output_type"
OUTPUT_HANDLE_METADATA_KEY = "output_handle"
RUN_ID_METADATA_KEY = "run_id"
TOOL_RUN_IDS_METADATA_KEY = "tool_run_ids"
RUN_METADATA_RECORDS_METADATA_KEY = "run_metadata_records"
DURATION_SECONDS_METADATA_KEY = "duration_seconds"
MEM_RESIDENT_MAX_GIB_METADATA_KEY = "mem_resident_max_gib"


def _asset_key_str(asset_key: dg.AssetKey) -> str:
    return "/".join(asset_key.path)


def _producing_run_id(context: InputContext) -> str:
    upstream = context.upstream_output
    if upstream is None:
        raise ValueError("load_input requires an upstream output")
    return upstream.run_id


def _metadata_records_for_reader(
    reader: OutputReader,
    *,
    tool_run_ids: Sequence[str],
) -> list[Any]:
    """Records that can supply provenance metrics for this materialization.

    ``tool_run_ids`` are the empiroar runs the tool reported -- not the Dagster
    run id, which names no sidecar at all -- so the records are addressed rather
    than discovered. That matters in both directions: an asset that invokes its
    tool once per population wrote several sidecars and needs all of them, while
    a consolidated output tree may also hold a neighbouring run's, which must
    stay out of the aggregate.

    A reader with no run-metadata accessor (``RoarDataset``) falls back to its
    dataset ``summary``: it records the writer's duration and resource profile
    for the whole dataset, so it can supply provenance metrics but cannot be
    addressed by run ID.
    """
    accessor = run_metadata_accessor(reader)
    if accessor is None:
        summary = getattr(reader, "summary", None)
        return [] if summary is None else [summary]
    # Custom readers can still expose a bare record.
    if not hasattr(accessor, "to_records"):
        return [accessor]
    return select_run_metadata_records(
        accessor,
        run_ids=tool_run_ids,
        output_path=reader.output_path,
    )


def _aggregated_metrics(
    handle: OutputHandle,
    readers: Mapping[str, ReaderFactory] = DEFAULT_READERS,
) -> AggregatedRunMetrics | None:
    reader = get_reader(handle.output_type, handle.root_dir, readers)
    records = _metadata_records_for_reader(reader, tool_run_ids=handle.tool_run_ids)
    return aggregate_run_metrics(records)


def provenance_metadata(
    handle: OutputHandle, readers: Mapping[str, ReaderFactory] = DEFAULT_READERS
) -> Mapping[str, dg.MetadataValue]:
    """Record information about how the output was produced.
    Optionally include duration and memory usage if available from the reader.

    Metrics are aggregated over every tool call the materialization made: summed
    for duration, maxed for peak memory (see ``core/run_metrics.py``). The record
    count is surfaced alongside them when it exceeds one, because a summed
    duration means something different from a single call's and the reader of a
    Dagster materialization should not have to infer which it is looking at.

    Args:
        handle: The output handle to record provenance for.

    Returns:
        A dictionary of metadata values.
    """
    aggregated = _aggregated_metrics(handle, readers)

    values: dict[str, dg.MetadataValue] = {
        OUTPUT_HANDLE_METADATA_KEY: dg.MetadataValue.text(handle.root_dir),
        OUTPUT_TYPE_METADATA_KEY: dg.MetadataValue.text(handle.output_type),
        RUN_ID_METADATA_KEY: dg.MetadataValue.text(handle.run_id),
    }
    if handle.tool_run_ids:
        values[TOOL_RUN_IDS_METADATA_KEY] = dg.MetadataValue.text(
            ", ".join(handle.tool_run_ids)
        )
    if aggregated is not None:
        if aggregated.duration_seconds is not None:
            values[DURATION_SECONDS_METADATA_KEY] = dg.MetadataValue.float(
                aggregated.duration_seconds
            )
        if aggregated.mem_resident_max_gib is not None:
            values[MEM_RESIDENT_MAX_GIB_METADATA_KEY] = dg.MetadataValue.float(
                aggregated.mem_resident_max_gib
            )
        if aggregated.record_count > 1:
            values[RUN_METADATA_RECORDS_METADATA_KEY] = dg.MetadataValue.int(
                aggregated.record_count
            )
    if handle.tool:
        values["tool"] = dg.MetadataValue.text(handle.tool)
    return values


class OutputIOManager(ConfigurableIOManager):
    """Stores output handles + provenance; tools write bytes at addressed paths."""

    output_addressing: OutputAddressing
    history_store: DeltaHistoryStore
    _readers: Mapping[str, ReaderFactory] = PrivateAttr(
        default_factory=lambda: dict(DEFAULT_READERS)
    )

    def set_readers(self, readers: Mapping[str, ReaderFactory]) -> None:
        self._readers = readers

    def reader_for(self, output_type: str, path: str) -> OutputReader:
        """Construct the reader for ``output_type`` from the build-scoped mapping.

        Public seam over the mapping installed by ``set_readers`` so callers
        (and tests) can exercise a provider-supplied reader without reaching
        into private state.
        """
        return get_reader(output_type, path, self._readers)

    def _handle_record(
        self, handle: OutputHandle, *, asset_key: str
    ) -> OutputHandleRecord:
        return OutputHandleRecord(
            run_id=handle.run_id,
            asset_key=asset_key,
            case_id=handle.case_id,
            tool=handle.tool,
            config_hash=handle.config_hash,
            commit=handle.commit,
            tool_version=handle.tool_version,
            build_profile=handle.build_profile,
            feature_flags=handle.feature_flags,
            target_arch=handle.target_arch,
            invocation_mechanism=handle.invocation_mechanism,
            output_handle=handle.root_dir,
        )

    def _metrics_from_handle(
        self,
        handle: OutputHandle,
        *,
        asset_key: str,
    ) -> list[MetricRecord]:
        """Metrics for the materialization, aggregated over its tool calls.

        ``run_id`` on each record stays the Dagster run id: it is the join key
        into ``runs``. The empiroar runs the values came from are named by
        ``handle.tool_run_ids``.
        """
        aggregated = _aggregated_metrics(handle, self._readers)
        if aggregated is None:
            return []
        metrics: list[MetricRecord] = []
        if aggregated.duration_seconds is not None:
            metrics.append(
                MetricRecord(
                    run_id=handle.run_id,
                    asset_key=asset_key,
                    name="duration_seconds",
                    value=aggregated.duration_seconds,
                    unit="s",
                    source="run_metadata",
                    direction="lower_is_better",
                )
            )
        if aggregated.mem_resident_max_gib is not None:
            metrics.append(
                MetricRecord(
                    run_id=handle.run_id,
                    asset_key=asset_key,
                    name="mem_resident_max_gib",
                    value=aggregated.mem_resident_max_gib,
                    unit="GiB",
                    source="run_metadata",
                    direction="lower_is_better",
                )
            )
        if aggregated.record_count > 1:
            # Only recorded when it is not the obvious 1, so single-call assets
            # keep the metric set they have always had. Without it a summed
            # duration in the history store is indistinguishable from a single
            # call's, and the two are not comparable.
            metrics.append(
                MetricRecord(
                    run_id=handle.run_id,
                    asset_key=asset_key,
                    name="run_metadata_records",
                    value=float(aggregated.record_count),
                    unit="records",
                    source="run_metadata",
                    direction="",
                )
            )
        return metrics

    def _resolve_output_type(self, context: InputContext) -> str:
        upstream = context.upstream_output
        if upstream is None:
            raise ValueError("load_input requires an upstream output")

        definition_metadata = context.definition_metadata or {}
        if "output_type" in definition_metadata:
            return str(definition_metadata["output_type"])

        upstream_metadata = upstream.definition_metadata or {}
        if "output_type" in upstream_metadata:
            return str(upstream_metadata["output_type"])

        asset_key = _asset_key_str(upstream.asset_key)
        if asset_key == "gwas":
            return "gwas_results"
        raise ValueError(
            f"cannot resolve output type for upstream asset {asset_key!r}; "
            f"set asset metadata output_type"
        )

    def handle_output(self, context: OutputContext, obj: OutputHandle) -> None:
        if not isinstance(obj, OutputHandle):
            raise TypeError(
                f"OutputIOManager expects OutputHandle, got {type(obj).__name__}"
            )
        # Written before anything reads the output: an asset check receives an
        # ``OutputReader`` and a promoted baseline is a bare directory, so this is
        # the only way those readers can tell which runs the materialization
        # performed.
        write_tool_runs_marker(obj.root_dir, obj.tool_run_ids)
        metadata = provenance_metadata(obj, self._readers)
        if metadata:
            context.add_output_metadata(dict(metadata))
        asset_key = _asset_key_str(context.asset_key)
        self.history_store.record_output(
            self._handle_record(obj, asset_key=asset_key),
            self._metrics_from_handle(obj, asset_key=asset_key),
        )

    def load_input(self, context: InputContext) -> OutputReader:
        upstream = context.upstream_output
        if upstream is None:
            raise ValueError("load_input requires an upstream output")

        asset_key = _asset_key_str(upstream.asset_key)
        run_id = _producing_run_id(context)
        path = self.output_addressing.locate(asset_key, run_id)
        output_type = self._resolve_output_type(context)
        return self.reader_for(output_type, path)

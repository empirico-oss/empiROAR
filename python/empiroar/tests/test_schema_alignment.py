"""CI checks: Python record fields align with Rust Arrow schemas."""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Any, get_args

import empiroar.core._empiroar as _ext
from empiroar.results import results
from empiroar.results.records.metadata import (
    GrmAnalysisMetadata,
    GrmInputs,
    GrmRunMetadata,
    GwasConditionalAnalysisMetadata,
    GwasConditionalRunMetadata,
    GwasParameters,
    GwasRunMetadata,
    LdClumpAnalysisMetadata,
    LdClumpRunMetadata,
    LdPruneAnalysisMetadata,
    LdPruneRunMetadata,
    LdReportAnalysisMetadata,
    LdReportRunMetadata,
    PcaAnalysisMetadata,
    PcaInputs,
    PcaProjectAnalysisMetadata,
    PcaProjectRunMetadata,
    MetaRunMetadata,
    MulticomboAnalysisMetadata,
    MulticomboInputs,
    MulticomboParameters,
    MulticomboRunMetadata,
    MulticomboSummary,
    PcaRunMetadata,
    PhenoAssocRunMetadata,
    SampleQcAnalysisMetadata,
    SampleQcRunMetadata,
    VariantQcAnalysisMetadata,
    VariantQcRunMetadata,
    WgrParameters,
    WgrRunMetadata,
)
from empiroar.results.records.multicombo import (
    MulticomboDroppedCondition,
    MulticomboManifestRecord,
    MulticomboTermRecord,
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


def _rust_schema(ipc_fn) -> object:
    import io

    import pyarrow.ipc

    return pyarrow.ipc.open_stream(io.BytesIO(ipc_fn())).schema


def _rust_field_names(ipc_fn) -> set[str]:
    return set(_rust_schema(ipc_fn).names)


def _rust_field_names_ordered(ipc_fn) -> list[str]:
    return list(_rust_schema(ipc_fn).names)


def test_variant_qc_record_field_order_matches_rust_schema() -> None:
    python_order = [f.name for f in dataclasses.fields(VariantQcResultRecord)]
    rust_order = _rust_field_names_ordered(_ext.variant_qc_results_schema_ipc)
    assert python_order == rust_order


def test_sample_qc_record_field_order_matches_rust_schema() -> None:
    python_order = [f.name for f in dataclasses.fields(SampleQcResultRecord)]
    rust_order = _rust_field_names_ordered(_ext.sample_qc_results_schema_ipc)
    assert python_order == rust_order


def test_multicombo_manifest_records_match_rust_schema() -> None:
    schema = _rust_schema(_ext.multicombo_manifest_schema_ipc)
    assert [f.name for f in dataclasses.fields(MulticomboManifestRecord)] == list(
        schema.names
    )
    nested = {
        "terms": MulticomboTermRecord,
        "dropped_conditions": MulticomboDroppedCondition,
    }
    for column, record in nested.items():
        item = schema.field(column).type.value_type
        assert [f.name for f in dataclasses.fields(record)] == [
            item.field(i).name for i in range(item.num_fields)
        ], column


def test_gwas_required_fields_are_leading_and_non_optional() -> None:
    """A subset can omit every column after the required prefix."""
    required = (
        "genetic_entity_id",
        "phenotype_id",
        "sample_set_id",
        "chrom",
        "position",
    )
    fields = dataclasses.fields(GwasResultRecord)
    assert tuple(field.name for field in fields[: len(required)]) == required
    for field in fields[len(required) :]:
        assert field.default is None, field.name


def test_gwas_batch_translates_each_column_to_the_correct_field() -> None:
    import pyarrow

    schema = _rust_schema(_ext.gwas_results_schema_ipc)
    columns = [_sentinel_column(field, True) for field in schema]
    batch = pyarrow.RecordBatch.from_arrays(columns, schema=schema)
    record = _ext.translate_gwas_batch(batch)[0]
    for field in schema:
        expected = _expected_value(field, True)
        actual = getattr(record, field.name)
        if isinstance(expected, float):
            assert actual == expected, field.name
        else:
            assert actual == expected, field.name


def test_gwas_subset_batch_yields_none_for_absent_columns() -> None:
    import pyarrow

    schema = _rust_schema(_ext.gwas_results_schema_ipc)
    kept = ["genetic_entity_id", "position", "p_value"]
    subset = pyarrow.schema([schema.field(name) for name in kept])
    columns = [_sentinel_column(field, True) for field in subset]
    batch = pyarrow.RecordBatch.from_arrays(columns, schema=subset)
    record = _ext.translate_gwas_batch(batch)[0]
    assert record.genetic_entity_id == "genetic_entity_id"
    assert record.p_value == len("p_value")
    assert record.phenotype_id is None
    assert record.beta is None
    assert record.regression_type is None


def test_gwas_resolved_strategy_matches_openapi() -> None:
    from empiroar.results.records.metadata import ResolvedGwasStrategy

    schema = _load_schema("gwas_run_metadata.schema.json")
    python_fields = {field.name for field in dataclasses.fields(ResolvedGwasStrategy)}
    assert python_fields == _openapi_names(
        schema, "$defs", "ResolvedGwasStrategy", "properties"
    )


def test_gwas_analysis_metadata_and_scheduling_match_openapi() -> None:
    from empiroar.results.records.metadata import (
        GwasAnalysisMetadata,
        SchedulingEstimate,
        SchedulingExecuted,
        SchedulingMetadata,
        SchedulingObserved,
        SliceWidthSource,
    )

    schema = _load_schema("gwas_run_metadata.schema.json")
    assert {field.name for field in dataclasses.fields(GwasAnalysisMetadata)} == (
        _openapi_names(schema, "properties", "analysis_specific", "properties")
    )
    for definition, record in (
        ("Scheduling", SchedulingMetadata),
        ("SchedulingEstimate", SchedulingEstimate),
        ("SchedulingExecuted", SchedulingExecuted),
        ("SchedulingObserved", SchedulingObserved),
    ):
        assert {field.name for field in dataclasses.fields(record)} == _openapi_names(
            schema, "$defs", definition, "properties"
        ), definition
    estimate: Any = schema["$defs"]["SchedulingEstimate"]
    assert estimate["properties"]["source"]["enum"] == list(get_args(SliceWidthSource))
    budget_fields = [
        field.name
        for field in dataclasses.fields(SchedulingEstimate)
        if field.name not in ("source", "width")
    ]
    assert estimate["else"]["required"] == budget_fields


def test_sample_set_metadata_matches_openapi() -> None:
    from empiroar.results.records.metadata import SampleSetMetadata

    schema = _load_schema("gwas_run_metadata.schema.json")
    python_fields = {field.name for field in dataclasses.fields(SampleSetMetadata)}
    assert python_fields == _openapi_names(
        schema, "$defs", "SampleSetMetadata", "properties"
    )


def test_phenotype_timing_matches_openapi() -> None:
    from empiroar.results.records.metadata import PhenotypeTiming

    schema = _load_schema("gwas_run_metadata.schema.json")
    python_fields = {field.name for field in dataclasses.fields(PhenotypeTiming)}
    assert python_fields == _openapi_names(
        schema, "$defs", "PhenotypeTiming", "properties"
    )


def test_phenotype_regression_stats_match_openapi() -> None:
    from empiroar.results.records.metadata import PhenotypeRegressionStats

    schema = _load_schema("gwas_run_metadata.schema.json")
    python_fields = [
        field.name for field in dataclasses.fields(PhenotypeRegressionStats)
    ]
    definition: Any = schema["$defs"]["PhenotypeRegressionStats"]
    assert set(python_fields) == set(definition["properties"])
    assert python_fields == definition["required"]
    assert definition["properties"]["n_fisher_exact_by_route"] == {
        "$ref": "#/$defs/FisherRouteCounts"
    }


def test_fisher_route_counts_match_openapi() -> None:
    from empiroar.results.records.metadata import FisherRouteCounts

    schema: Any = _load_schema("gwas_run_metadata.schema.json")
    python_fields = {field.name for field in dataclasses.fields(FisherRouteCounts)}
    assert python_fields == _openapi_names(
        schema, "$defs", "FisherRouteCounts", "properties"
    )
    by_route = schema["$defs"]["RegressionStatistics"]["properties"][
        "n_fisher_exact_by_route"
    ]
    assert by_route["$ref"] == "#/$defs/FisherRouteCounts"


def test_gwas_parameters_match_openapi() -> None:
    schema = _load_schema("gwas_run_metadata.schema.json")
    python_fields = {field.name for field in dataclasses.fields(GwasParameters)}
    assert python_fields == _openapi_names(
        schema, "$defs", "GwasParameters", "properties"
    )
    assert "output_columns" in python_fields
    assert "min_qt_samples" in python_fields


def test_gwas_wgr_inputs_match_openapi() -> None:
    """``inputs`` field names match, including ``variant_list_sources``."""
    from empiroar.results.records.metadata import GwasInputs, WgrInputs

    for filename, inputs_def, inputs_cls in (
        ("gwas_run_metadata.schema.json", "GwasInputs", GwasInputs),
        ("wgr_run_metadata.schema.json", "WgrInputs", WgrInputs),
    ):
        schema: Any = _load_schema(filename)
        properties = schema["$defs"][inputs_def]["properties"]
        assert {f.name for f in dataclasses.fields(inputs_cls)} == set(properties)
        assert properties["variant_list_sources"]["items"] == {
            "$ref": "run_metadata_envelope.schema.json#/$defs/VariantListSourceProvenance"
        }, filename


def test_wgr_parameters_match_openapi() -> None:
    schema = _load_schema("wgr_run_metadata.schema.json")
    python_fields = {field.name for field in dataclasses.fields(WgrParameters)}
    assert python_fields == _openapi_names(
        schema, "$defs", "WgrParameters", "properties"
    )
    assert "min_qt_samples" in python_fields


def test_gwas_record_field_order_matches_rust_schema() -> None:
    """Native translate_gwas_batch uses positional dataclass construction."""
    python_order = [f.name for f in dataclasses.fields(GwasResultRecord)]
    rust_order = _rust_field_names_ordered(_ext.gwas_results_schema_ipc)
    assert python_order == rust_order


def test_wgr_record_field_order_matches_rust_schema() -> None:
    """Native translate_wgr_batch uses positional dataclass construction."""
    python_order = [f.name for f in dataclasses.fields(WgrResultRecord)]
    rust_order = _rust_field_names_ordered(_ext.wgr_schema_ipc)
    assert python_order == rust_order


def test_meta_record_field_order_matches_rust_schema() -> None:
    """Native translate_meta_batch uses positional dataclass construction."""
    python_order = [f.name for f in dataclasses.fields(MetaResultRecord)]
    rust_order = _rust_field_names_ordered(_ext.meta_results_schema_ipc)
    assert python_order == rust_order


def test_ld_pair_record_field_order_matches_rust_schema() -> None:
    """Native translate_ld_pair_batch uses positional dataclass construction.

    The pairs schema exposes the superset (``dprime`` present); an ``r2``-only
    run simply yields a null ``dprime`` column, so the field order must match.
    """
    python_order = [f.name for f in dataclasses.fields(LdPairRecord)]
    rust_order = _rust_field_names_ordered(_ext.ld_pairs_schema_ipc)
    assert python_order == rust_order


def test_ld_clump_record_field_order_matches_rust_schema() -> None:
    """Native translate_ld_clump_batch uses positional dataclass construction."""
    python_order = [f.name for f in dataclasses.fields(LdClumpRecord)]
    rust_order = _rust_field_names_ordered(_ext.ld_clump_schema_ipc)
    assert python_order == rust_order


def test_pheno_assoc_record_field_order_matches_rust_schema() -> None:
    """Native translate_pheno_assoc_batch uses positional dataclass construction."""
    python_order = [f.name for f in dataclasses.fields(PhenoAssocResultRecord)]
    rust_order = _rust_field_names_ordered(_ext.pheno_assoc_results_schema_ipc)
    assert python_order == rust_order


def test_pheno_assoc_exported_schema_keeps_its_partition_columns() -> None:
    """The exported schema is the logical row, not the physical file schema.

    ``sample_set_id``/``response_id`` are written only into the Hive path, so the
    reader relies on this schema plus ``partitioning="hive"`` to reconstruct
    them. Exporting the physical schema instead would break record translation
    with ``record batch missing column 'response_id'``.
    """
    rust_fields = _rust_field_names(_ext.pheno_assoc_results_schema_ipc)
    assert {"sample_set_id", "response_id"} <= rust_fields


def _sentinel_column(field, populated: bool) -> object:
    """A single-row Arrow array for ``field``.

    ``populated`` selects a distinct in-range value per column so a transposed
    or mislabeled accessor surfaces as a value mismatch; when ``False`` and the
    field is nullable, the row is null to exercise the optional path.
    """
    import pyarrow

    if field.nullable and not populated:
        return pyarrow.array([None], type=field.type)
    if pyarrow.types.is_string(field.type):
        return pyarrow.array([field.name], type=field.type)
    if pyarrow.types.is_boolean(field.type):
        return pyarrow.array([True], type=field.type)
    if pyarrow.types.is_unsigned_integer(field.type):
        return pyarrow.array([len(field.name)], type=field.type)
    if pyarrow.types.is_floating(field.type):
        return pyarrow.array([float(len(field.name))], type=field.type)
    raise AssertionError(f"unhandled sentinel type for {field.name}: {field.type}")


def _expected_value(field, populated: bool) -> object:
    import pyarrow

    if field.nullable and not populated:
        return None
    if pyarrow.types.is_string(field.type):
        return field.name
    if pyarrow.types.is_boolean(field.type):
        return True
    return len(field.name)


def test_pheno_assoc_batch_translates_each_column_to_the_correct_field() -> None:
    """Value-level round-trip: every schema column lands on its own record field.

    Guards the native accessor projection (built once from the schema's
    ``DataType``/nullability) against transposed or mislabeled columns, which the
    name/order checks above cannot catch.
    """
    import pyarrow

    schema = _rust_schema(_ext.pheno_assoc_results_schema_ipc)

    for populated in (True, False):
        columns = [_sentinel_column(f, populated) for f in schema]
        batch = pyarrow.RecordBatch.from_arrays(columns, schema=schema)
        records = _ext.translate_pheno_assoc_batch(batch)
        assert len(records) == 1
        record = records[0]
        for field in schema:
            expected = _expected_value(field, populated)
            actual = getattr(record, field.name)
            if isinstance(expected, float):
                assert actual == expected, field.name
            else:
                assert actual == expected, field.name


# --- experimental: pairwise MR ------------------------------------------------
#
# Prototype schemas, but the alignment guard is not optional: `translate_mr_batch`
# constructs records **positionally** from the schema's field order, so a column
# inserted mid-schema silently shifts every later value into the wrong field
# without any type error to catch it (many neighbouring columns share a type).


def test_mr_result_record_field_order_matches_rust_schema() -> None:
    """Positional construction makes order the contract, not just membership."""
    python_order = [f.name for f in dataclasses.fields(MrResultRecord)]
    rust_order = _rust_field_names_ordered(_ext.mr_results_schema_ipc)
    assert python_order == rust_order


def test_mr_instrument_record_field_order_matches_rust_schema() -> None:
    python_order = [f.name for f in dataclasses.fields(MrInstrumentRecord)]
    rust_order = _rust_field_names_ordered(_ext.mr_instruments_results_schema_ipc)
    assert python_order == rust_order


def test_mr_results_schema_keeps_outcome_id_and_exposure_id() -> None:
    """`outcome_id` is the Hive partition column and `exposure_id` a file column.

    Both must be present in the exported (logical) schema: a reader that lost
    `exposure_id` could not tell which direction an estimate is for, and one that
    lost `outcome_id` could not tell which trait was affected.
    """
    rust_fields = _rust_field_names(_ext.mr_results_schema_ipc)
    assert {"outcome_id", "exposure_id"} <= rust_fields
    instrument_fields = _rust_field_names(_ext.mr_instruments_results_schema_ipc)
    assert {"outcome_id", "exposure_id"} <= instrument_fields


def test_mr_diagnostics_are_flattened_into_the_row() -> None:
    """The Rust row nests `MrDiagnosticColumns`; the schema flattens it.

    The dataclass mirrors the *schema*, not the Rust struct, so these columns are
    top-level fields. Pinned because a future nested group would otherwise be
    silently mismatched against a flat dataclass.
    """
    python_fields = {f.name for f in dataclasses.fields(MrResultRecord)}
    for column in (
        "heterogeneity_q",
        "heterogeneity_p",
        "i_squared",
        "egger_intercept",
        "mean_f_statistic",
        "converged",
        "iterations",
    ):
        assert column in python_fields, column


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_LD_METADATA_SCHEMAS = (
    (
        "ld_run_metadata.schema.json",
        LdReportRunMetadata,
        "LdReportAnalysisMetadata",
        LdReportAnalysisMetadata,
    ),
    (
        "ld_prune_run_metadata.schema.json",
        LdPruneRunMetadata,
        "LdPruneAnalysisMetadata",
        LdPruneAnalysisMetadata,
    ),
    (
        "ld_clump_run_metadata.schema.json",
        LdClumpRunMetadata,
        "LdClumpAnalysisMetadata",
        LdClumpAnalysisMetadata,
    ),
)


def _openapi_names(schema: dict[str, object], *path: str) -> set[str]:
    node: object = schema
    for key in path:
        assert isinstance(node, dict), path
        node = node[key]
    assert isinstance(node, dict), path
    return set(node)


def _load_schema(filename: str) -> dict[str, object]:
    return json.loads(
        (_REPO_ROOT / "crates" / "empiroar" / "schemas" / filename).read_text()
    )


def _assert_run_metadata_matches_openapi(
    rows: tuple[tuple[str, type, str, type], ...],
) -> None:
    envelope = _load_schema("run_metadata_envelope.schema.json")
    required = set(envelope["required"])
    assert envelope["properties"]["metadata_schema_version"]["const"] == 3
    assert "parameter_resolution" in required
    for filename, envelope_cls, payload_def, payload_cls in rows:
        schema = _load_schema(filename)
        assert schema["$ref"] == "run_metadata_envelope.schema.json", filename
        # A $ref composes with sibling keywords. An analysis schema must not
        # pin an older version of its own; the envelope's const is the version.
        properties = schema.get("properties", {})
        assert isinstance(properties, dict)
        version = properties.get("metadata_schema_version")
        assert not isinstance(version, dict) or version.get("const") in (
            None,
            3,
        ), filename
        python_envelope = {f.name for f in dataclasses.fields(envelope_cls)}
        assert python_envelope == _openapi_names(envelope, "properties"), filename
        assert required <= python_envelope, filename
        python_payload = {f.name for f in dataclasses.fields(payload_cls)}
        assert python_payload == _openapi_names(
            schema, "$defs", payload_def, "properties"
        ), filename


_ENVELOPE_WITHOUT_A_DEDICATED_SCHEMA_TEST = (
    GwasRunMetadata,
    WgrRunMetadata,
    MetaRunMetadata,
    PhenoAssocRunMetadata,
)


def test_every_run_metadata_dataclass_carries_the_v3_envelope_fields() -> None:
    """Readers that have no analysis schema of their own still match the envelope.

    GWAS, WGR, meta, and pheno-assoc sidecars use the same required header.
    ``parameter_resolution`` is required; a dataclass that omits it would drop
    the field the Rust writer always emits.
    """
    envelope = _load_schema("run_metadata_envelope.schema.json")
    required = set(envelope["required"])
    assert "parameter_resolution" in required
    assert envelope["properties"]["metadata_schema_version"]["const"] == 3
    for envelope_cls in _ENVELOPE_WITHOUT_A_DEDICATED_SCHEMA_TEST:
        names = {f.name for f in dataclasses.fields(envelope_cls)}
        assert names == _openapi_names(envelope, "properties"), envelope_cls.__name__
        assert required <= names, envelope_cls.__name__
        version = next(
            f
            for f in dataclasses.fields(envelope_cls)
            if f.name == "metadata_schema_version"
        )
        assert version.default == 3, envelope_cls.__name__


def test_ld_run_metadata_dataclasses_match_openapi_schemas() -> None:
    """Envelope + analysis_specific field names match the OpenAPI JSON schemas."""
    _assert_run_metadata_matches_openapi(_LD_METADATA_SCHEMAS)


# The golden ld-prune completed sidecar: a full sample-set row written by
# the real Rust serde serialization (receipts included), which is exactly
# the "full row" the native-record wire-key pin below is built from.
_PRUNE_FIXTURE_ROW = (
    pathlib.Path(__file__).parent
    / "fixtures"
    / "run_metadata"
    / "ld-prune"
    / "metadata"
    / "ld_prune_run__fixture-completed.jsonl"
)


def test_ld_prune_native_record_wire_keys_match_the_nested_schema_defs() -> None:
    """The PyO3 prune records' canonical wire keys equal the schema's defs.

    ``$defs.SampleSetSummary`` / ``$defs.ChromosomeStats`` document the
    nested sidecar rows, and the native records serialize exactly those
    rows: ``to_dict()`` of a full row names precisely the documented
    properties, so a field added to either side without the other fails
    here.
    """
    schema = _load_schema("ld_prune_run_metadata.schema.json")
    envelope = json.loads(_PRUNE_FIXTURE_ROW.read_text())
    sample_set = envelope["analysis_specific"]["sample_sets"][0]
    (chrom_pair,) = sample_set["per_chromosome"]

    record = _ext.LdPruneSampleSetSummary.from_dict(sample_set)
    assert set(record.to_dict()) == _openapi_names(
        schema, "$defs", "SampleSetSummary", "properties"
    )
    chrom = _ext.LdPruneChromosomeStats.from_dict(chrom_pair[1])
    assert set(chrom.to_dict()) == _openapi_names(
        schema, "$defs", "ChromosomeStats", "properties"
    )


_PCA_GRM_METADATA_SCHEMAS = (
    (
        "pca_run_metadata.schema.json",
        PcaRunMetadata,
        "PcaAnalysisMetadata",
        PcaAnalysisMetadata,
    ),
    (
        "pca_project_run_metadata.schema.json",
        PcaProjectRunMetadata,
        "PcaProjectAnalysisMetadata",
        PcaProjectAnalysisMetadata,
    ),
    (
        "grm_run_metadata.schema.json",
        GrmRunMetadata,
        "GrmAnalysisMetadata",
        GrmAnalysisMetadata,
    ),
)


def test_pca_grm_run_metadata_dataclasses_match_openapi_schemas() -> None:
    """Envelope + analysis_specific field names match the OpenAPI JSON schemas."""
    _assert_run_metadata_matches_openapi(_PCA_GRM_METADATA_SCHEMAS)


def test_pca_grm_inputs_match_openapi_schemas() -> None:
    """``inputs`` field names match, and ``variant_list_sources`` entries are
    the envelope's shared ``VariantListSourceProvenance`` def."""
    for filename, inputs_def, inputs_cls in (
        ("pca_run_metadata.schema.json", "PcaInputs", PcaInputs),
        ("grm_run_metadata.schema.json", "GrmInputs", GrmInputs),
    ):
        schema: Any = _load_schema(filename)
        properties = schema["$defs"][inputs_def]["properties"]
        assert {f.name for f in dataclasses.fields(inputs_cls)} == set(properties)
        assert properties["variant_list_sources"]["items"] == {
            "$ref": "run_metadata_envelope.schema.json#/$defs/VariantListSourceProvenance"
        }, filename


_QC_CONDITIONAL_METADATA_SCHEMAS = (
    (
        "variant_qc_run_metadata.schema.json",
        VariantQcRunMetadata,
        "VariantQcAnalysisMetadata",
        VariantQcAnalysisMetadata,
    ),
    (
        "sample_qc_run_metadata.schema.json",
        SampleQcRunMetadata,
        "SampleQcAnalysisMetadata",
        SampleQcAnalysisMetadata,
    ),
    (
        "gwas_conditional_run_metadata.schema.json",
        GwasConditionalRunMetadata,
        "GwasConditionalAnalysisMetadata",
        GwasConditionalAnalysisMetadata,
    ),
)


def test_qc_conditional_run_metadata_dataclasses_match_openapi_schemas() -> None:
    """Envelope + analysis_specific field names match the OpenAPI JSON schemas."""
    _assert_run_metadata_matches_openapi(_QC_CONDITIONAL_METADATA_SCHEMAS)


def test_multicombo_run_metadata_dataclasses_match_openapi_schema() -> None:
    """Envelope, payload, and every nested payload block match the schema."""
    filename = "multicombo_run_metadata.schema.json"
    _assert_run_metadata_matches_openapi(
        (
            (
                filename,
                MulticomboRunMetadata,
                "MulticomboAnalysisMetadata",
                MulticomboAnalysisMetadata,
            ),
        )
    )
    schema = _load_schema(filename)
    for payload_def, payload_cls in (
        ("MulticomboInputs", MulticomboInputs),
        ("MulticomboParameters", MulticomboParameters),
        ("MulticomboSummary", MulticomboSummary),
    ):
        python = {f.name for f in dataclasses.fields(payload_cls)}
        assert python == _openapi_names(schema, "$defs", payload_def, "properties")


_READER_ANALYSIS_TYPES: tuple[tuple[type, tuple[str, ...]], ...] = (
    (results.GwasResults, ("gwas",)),
    (results.MetaResults, ("meta_ivw_fe", "meta_ivw_re_dl")),
    (results.WgrResults, ("wgr",)),
    (results.PhenoAssocResults, ("pheno_assoc",)),
    (results.MrResults, ("causal_pairwise_mr",)),
    (results.MrInstrumentsResults, ("causal_pairwise_mr",)),
    (results.LdPairsResults, ("ld",)),
    (results.LdPruneResults, ("ld-prune",)),
    (results.LdClumpResults, ("ld-clump",)),
    (results.PcaResults, ("pca",)),
    (results.PcaProjectResults, ("pca-project",)),
    (results.GrmResults, ("grm",)),
    (results.VariantQcResults, ("variant-qc",)),
    (results.SampleQcResults, ("sample-qc",)),
    (results.GwasConditionalResults, ("gwas-conditional",)),
    (results.GwasFilterResults, ("gwas_filter",)),
    (results.SusiexResults, ("finemap_susiex",)),
    (results.MulticomboResults, ("multicombo",)),
)
_WITHOUT_A_METADATA_READER = frozenset({"gwas_conditional_loci"})


def test_every_susiex_reader_table_has_a_rust_schema_and_an_accessor() -> None:
    for name in results.SusiexResults.TABLES:
        schema = _rust_schema(lambda: _ext.finemap_susiex_schema_ipc(name))
        assert schema.names[0] == "phenotype_id", name
        assert callable(getattr(results.SusiexResults, name)), name


def test_reader_prefixes_name_the_sidecars_the_rust_writer_writes() -> None:
    rust = _ext.run_metadata_file_names("r1")
    for reader, analysis_types in _READER_ANALYSIS_TYPES:
        python = tuple(f"{prefix}r1.jsonl" for prefix in reader._RUN_PREFIXES)
        assert python == tuple(rust[t] for t in analysis_types), reader.__name__


def test_every_rust_run_kind_has_a_python_reader() -> None:
    covered = {t for _, types in _READER_ANALYSIS_TYPES for t in types}
    assert set(_ext.run_metadata_file_names("r1")) == (
        covered | _WITHOUT_A_METADATA_READER
    )

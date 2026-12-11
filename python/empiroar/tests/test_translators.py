"""Round-trip tests for GWAS/WGR record and metadata translators."""

from __future__ import annotations

import json
import pathlib
import re

import pyarrow
import pytest

import empiroar.core._empiroar as _ext
from empiroar.results.location import ipc_bytes_to_schema, result_location_from_path
from empiroar.results.records.metadata import (
    CovariateColumnNullCount,
    CovariateMissingnessMetadata,
    PhenotypeTiming,
    ErrorRecord,
    ErrorSummary,
    GwasFilterAnalysisMetadata,
    GwasFilterMissingPartition,
    GwasFilterRunMetadata,
    GwasInputs,
    GwasParameters,
    GwasRunMetadata,
    GrmInputs,
    GrmParameters,
    PcaInputs,
    PcaProjectInputs,
    LdClumpInputs,
    LdClumpParameters,
    LdClumpRunMetadata,
    LdPruneInputs,
    LdPruneParameters,
    LdPruneRunMetadata,
    LdReportInputs,
    LdReportParameters,
    LdReportRunMetadata,
    LdSampleSubsetProvenance,
    LdVariantQcParameters,
    VariantQcThresholdsMetadata,
    VariantQcFilterStatsMetadata,
    MachineInfo,
    ParameterResolutionEntry,
    PairwiseMrRunMetadata,
    PhenoAssocAnalysisMetadata,
    PhenoAssocParameters,
    PhenoAssocRunMetadata,
    ResourceProfileSummary,
    VariantListSourceProvenance,
    WgrInputs,
    WgrParameters,
    WgrRunMetadata,
    from_dict,
)
from empiroar.results.records.results import (
    GwasResultRecord,
    VariantQcResultRecord,
    WgrResultRecord,
)
from empiroar.results.translators.metadata import (
    GwasConditionalMetadataTranslator,
    GwasFilterMetadataTranslator,
    GwasMetadataTranslator,
    GrmMetadataTranslator,
    LdClumpMetadataTranslator,
    LdPruneMetadataTranslator,
    LdReportMetadataTranslator,
    MetaMetadataTranslator,
    PcaMetadataTranslator,
    PcaProjectMetadataTranslator,
    PairwiseMrMetadataTranslator,
    PhenoAssocMetadataTranslator,
    VariantQcMetadataTranslator,
    WgrMetadataTranslator,
)
from empiroar.results.translators.results import (
    GwasRecordTranslator,
    VariantQcRecordTranslator,
    WgrRecordTranslator,
)


def _incomplete_covariate_missingness_raw() -> dict[str, object]:
    return {
        "n_samples_dropped_missing_covariates": 5,
        "n_samples_missing_covariate_row": 3,
        "n_samples_nonfinite_covariate_values": 2,
        "covariate_column_null_counts": [
            {"name": "PC1", "n_null": 4},
            {"name": "PC2", "n_null": 3},
        ],
    }


def _complete_covariate_missingness_raw() -> dict[str, object]:
    return {
        "n_samples_dropped_missing_covariates": 0,
        "n_samples_missing_covariate_row": 0,
        "n_samples_nonfinite_covariate_values": 0,
        "covariate_column_null_counts": [],
    }


def _assert_typed_covariate_missingness(
    parsed: CovariateMissingnessMetadata | None, raw: dict[str, object]
) -> None:
    assert isinstance(parsed, CovariateMissingnessMetadata)
    assert all(
        isinstance(column, CovariateColumnNullCount)
        for column in parsed.covariate_column_null_counts
    )
    assert parsed.to_dict() == raw


def _assert_incomplete_counts(parsed: CovariateMissingnessMetadata | None) -> None:
    assert parsed is not None
    assert parsed.n_samples_dropped_missing_covariates == 5
    assert parsed.n_samples_missing_covariate_row == 3
    assert parsed.n_samples_nonfinite_covariate_values == 2
    assert parsed.covariate_column_null_counts == [
        CovariateColumnNullCount(name="PC1", n_null=4),
        CovariateColumnNullCount(name="PC2", n_null=3),
    ]


class TestGwasRecordTranslator:
    def _make_batch(self) -> pyarrow.RecordBatch:
        schema = ipc_bytes_to_schema(_ext.gwas_results_schema_ipc())
        row = {
            "genetic_entity_id": "rs1",
            "phenotype_id": "phen1",
            "sample_set_id": "EUR",
            "chrom": "chr1",
            "position": 1,
            "effect_allele": "G",
            "other_allele": "A",
            "p_value": 0.01,
            "score_p_value": None,
            "firth_p_value": None,
            "spa_p_value": None,
            "fe_p_value": None,
            "chi_square": None,
            "neg_log10_p_value": None,
            "error_details": None,
            "error_kind": None,
            "score_beta": None,
            "firth_beta": None,
            "score_odds_ratio": None,
            "firth_odds_ratio": None,
            "contingency_odds_ratio": None,
            "standard_error": None,
            "regression_type": "logistic",
            "n_alt_cases": 1,
            "n_alt_controls": 1,
            "n_ref_cases": 1,
            "n_ref_controls": 1,
            "n_samples": 100,
            "n_cases": 50,
            "n_controls": 50,
            "n_alt_alleles": 1,
            "n_ref_alleles": 1,
            "aaf": 0.25,
            "aaf_cases": 0.5,
            "aaf_controls": 0.125,
            "min_cell_count": 25,
            "n_gt_missing": 0,
            "forced_firth": None,
            "forced_firth_attempted": None,
            "odds_ratio": None,
            "beta": None,
        }
        table = pyarrow.Table.from_pylist([row], schema=schema)
        return table.to_batches()[0]

    def test_translate_batch_produces_correct_record(self) -> None:
        schema = ipc_bytes_to_schema(_ext.gwas_results_schema_ipc())
        translator = GwasRecordTranslator(schema)
        batch = self._make_batch()
        records = list(translator.translate_batch(batch))
        assert len(records) == 1
        record = records[0]
        assert isinstance(record, GwasResultRecord)
        assert record.genetic_entity_id == "rs1"
        assert record.phenotype_id == "phen1"
        assert record.p_value == pytest.approx(0.01)

    def test_dict_style_access_equals_attribute_access(self) -> None:
        schema = ipc_bytes_to_schema(_ext.gwas_results_schema_ipc())
        translator = GwasRecordTranslator(schema)
        batch = self._make_batch()
        record = next(translator.translate_batch(batch))
        assert record["p_value"] == record.p_value
        assert record["genetic_entity_id"] == record.genetic_entity_id


class TestGwasRecordTranslatorOnFixture:
    def test_translate_fixture_rows(self, iter1_gwas_fixture: pathlib.Path) -> None:
        from empiroar.results.engines.arrow import ArrowParquetResultsEngine

        schema = ipc_bytes_to_schema(_ext.gwas_results_schema_ipc())
        translator = GwasRecordTranslator(schema)
        loc = result_location_from_path(
            str(iter1_gwas_fixture), schema_ipc=_ext.gwas_results_schema_ipc()
        )
        engine = ArrowParquetResultsEngine(storage=loc.storage, schema=schema)
        table = engine.to_arrow_table(filter=None, sort=None)
        all_records = []
        for batch in table.to_batches():
            all_records.extend(translator.translate_batch(batch))
        assert len(all_records) == 18
        assert all(isinstance(r, GwasResultRecord) for r in all_records)
        native_rows = table.to_pylist()
        for record, native_row in zip(all_records, native_rows):
            assert record.to_dict() == native_row


class TestGwasMetadataTranslator:
    def _minimal_raw(self) -> dict[str, object]:
        return {
            "metadata_schema_version": 3,
            "parameter_resolution": [],
            "analysis_type": "gwas",
            "run_id": "run001",
            "created_at": "2024-01-01T00:00:00Z",
            "output_root": "/out",
            "duration_seconds": 1.0,
            "tool_version": "0.1.0",
            "git_commit_hash": "abc",
            "machine_info": {
                "os": "linux",
                "arch": "x86_64",
                "num_cpus": 4,
                "cpu_info": "test",
                "blas_backend": "openblas",
            },
            "tags": [],
            "status": "ok",
            "analysis_specific": {
                "global_sample_intersection": {
                    "before_intersection": {"genotype": 100, "covariate": 100},
                    "per_phenotype": [{"phenotype_id": "phen1", "non_null_count": 90}],
                    "intersected_count": 90,
                },
                "inputs": {
                    "genetic_data_path": "/data/gen",
                    "phenotype_data_path": "/data/pheno",
                    "output_path": "/out",
                },
                "parameters": {
                    "num_threads": 1,
                    "block_size": 1000,
                    "min_cell_count_threshold": 5,
                    "firth_threshold": 0.05,
                    "write_mode": "overwrite",
                    "chromosomes": ["chr1", "chr2"],
                    "consistent_test_type_across_sample_sets": False,
                    "consistent_test_type_mcc_threshold": 0,
                    "consistent_test_type_mac_threshold": 0,
                    "consistent_test_type_p_threshold": 0.05,
                },
                "total_results_count": 18,
                "variants_processed_count": 6,
                "phenotype_ids_processed": ["phen1", "phen2", "phen3"],
                "sample_set_ids": ["EUR"],
                "results_file_count": 6,
                "sample_sets": [],
                "effect_allele_orientation": "alt",
            },
        }

    def test_translate_produces_gwas_run_metadata(self) -> None:
        translator = GwasMetadataTranslator()
        raw = self._minimal_raw()
        result = translator.translate(raw)
        assert isinstance(result, GwasRunMetadata)
        assert result.run_id == "run001"

    def test_translate_coerces_nested_dataclasses(self) -> None:
        translator = GwasMetadataTranslator()
        result = translator.translate(self._minimal_raw())
        assert isinstance(result.analysis_specific.parameters, GwasParameters)
        assert isinstance(result.machine_info, MachineInfo)
        assert isinstance(result.analysis_specific.inputs, GwasInputs)
        assert result.analysis_specific.parameters.num_threads == 1

    def test_gwas_variant_list_sources_parse_into_provenance_records(self) -> None:
        source = {
            "analysis_sample_set_id": "all_samples",
            "kind": "prune_root",
            "path": "/out/prune",
            "partition_sample_set_id": "all_samples",
            "owner_run_ids": ["prune-a"],
            "resolved_file_count": 2,
            "id_count": 21,
            "id_digest": "0123456789abcdef",
        }
        raw = self._minimal_raw()
        inputs = raw["analysis_specific"]["inputs"]
        assert isinstance(inputs, dict)
        inputs["variant_list_sources"] = [source]
        result = GwasMetadataTranslator().translate(raw)
        parsed = result.analysis_specific.inputs
        assert isinstance(parsed, GwasInputs)
        (entry,) = parsed.variant_list_sources
        assert isinstance(entry, VariantListSourceProvenance)
        assert entry.kind == "prune_root"
        assert entry.analysis_sample_set_id == "all_samples"
        assert parsed.to_dict()["variant_list_sources"] == [source]

    def test_wgr_variant_list_sources_parse_into_provenance_records(self) -> None:
        source = {
            "analysis_sample_set_id": "EUR",
            "kind": "prune_partition",
            "path": "/out/prune/sample_set_id=EUR",
            "partition_sample_set_id": "EUR",
            "owner_run_ids": ["prune-a"],
            "resolved_file_count": 2,
            "id_count": 21,
            "id_digest": "0123456789abcdef",
        }
        inputs = from_dict(
            WgrInputs,
            {
                "output_path": "/out/wgr",
                "variant_list_sources": [source],
            },
        )
        assert isinstance(inputs, WgrInputs)
        (entry,) = inputs.variant_list_sources
        assert entry.kind == "prune_partition"
        assert entry.analysis_sample_set_id == "EUR"
        assert inputs.to_dict()["variant_list_sources"] == [source]

    def test_translate_extra_field_ignored(self) -> None:
        translator = GwasMetadataTranslator()
        raw = self._minimal_raw()
        raw["experiment_label"] = "pilot"
        result = translator.translate(raw)
        assert isinstance(result, GwasRunMetadata)
        assert result.run_id == "run001"

    def _sample_set_raw(self, sample_set_id: str) -> dict[str, object]:
        return {
            "sample_set_id": sample_set_id,
            "sample_count": 50,
            "intersected_sample_count": 45,
            "phenotype_sample_counts": [],
            "results_count": 9,
            "results_file_count": 3,
            "output_partition_root": f"/out/sample_set_id={sample_set_id}",
            "loco_used": False,
        }

    def test_covariate_missingness_is_typed_per_sample_set(self) -> None:
        incomplete = _incomplete_covariate_missingness_raw()
        complete = _complete_covariate_missingness_raw()
        raw = self._minimal_raw()
        analysis = raw["analysis_specific"]
        assert isinstance(analysis, dict)
        parameters = analysis["parameters"]
        assert isinstance(parameters, dict)
        parameters["allow_missing_covariates"] = True
        analysis["sample_sets"] = [
            {**self._sample_set_raw("EUR"), "covariate_missingness": incomplete},
            {**self._sample_set_raw("AFR"), "covariate_missingness": complete},
        ]

        result = GwasMetadataTranslator().translate(raw)

        assert result.analysis_specific.parameters.allow_missing_covariates is True
        eur, afr = result.analysis_specific.sample_sets
        _assert_incomplete_counts(eur.covariate_missingness)
        _assert_typed_covariate_missingness(eur.covariate_missingness, incomplete)
        _assert_typed_covariate_missingness(afr.covariate_missingness, complete)

    def test_phenotype_timings_coerce_to_phenotype_timing(self) -> None:
        raw = self._minimal_raw()
        analysis = raw["analysis_specific"]
        assert isinstance(analysis, dict)
        analysis["sample_sets"] = [
            {
                **self._sample_set_raw("EUR"),
                "phenotype_timings": [
                    {"phenotype_id": "phen1", "chunk_worker_seconds": 1.25},
                ],
            }
        ]

        result = GwasMetadataTranslator().translate(raw)

        timings = result.analysis_specific.sample_sets[0].phenotype_timings
        assert timings == [
            PhenotypeTiming(phenotype_id="phen1", chunk_worker_seconds=1.25)
        ]
        assert isinstance(timings[0], PhenotypeTiming)

    def test_phenotype_timings_absent_stays_omitted(self) -> None:
        raw = self._minimal_raw()
        analysis = raw["analysis_specific"]
        assert isinstance(analysis, dict)
        analysis["sample_sets"] = [self._sample_set_raw("EUR")]

        result = GwasMetadataTranslator().translate(raw)

        assert result.analysis_specific.sample_sets[0].phenotype_timings is None

    def test_covariate_missingness_absent_reads_as_none(self) -> None:
        raw = self._minimal_raw()
        analysis = raw["analysis_specific"]
        assert isinstance(analysis, dict)
        analysis["sample_sets"] = [self._sample_set_raw("EUR")]

        result = GwasMetadataTranslator().translate(raw)

        assert result.analysis_specific.parameters.allow_missing_covariates is None
        assert result.analysis_specific.sample_sets[0].covariate_missingness is None

    def test_missing_metadata_schema_version_raises(self) -> None:
        translator = GwasMetadataTranslator()
        raw = self._minimal_raw()
        del raw["metadata_schema_version"]
        with pytest.raises(ValueError, match="analysis_specific") as excinfo:
            translator.translate(raw)
        message = str(excinfo.value)
        assert "v3" in message
        assert "run001" in message

    def test_omitted_status_defaults_to_ok(self) -> None:
        translator = GwasMetadataTranslator()
        raw = self._minimal_raw()
        del raw["status"]
        result = translator.translate(raw)
        assert result.status == "ok"
        assert result.metadata_schema_version == 3

    def test_translate_rejects_non_int_schema_version(self) -> None:
        translator = GwasMetadataTranslator()
        for version in (True, 3.0):
            raw = self._minimal_raw()
            raw["metadata_schema_version"] = version
            with pytest.raises(ValueError, match="analysis_specific"):
                translator.translate(raw)

    def test_translate_rejects_version_1_with_analysis_specific(self) -> None:
        translator = GwasMetadataTranslator()
        raw = self._minimal_raw()
        raw["metadata_schema_version"] = 1
        with pytest.raises(ValueError, match="analysis_specific") as excinfo:
            translator.translate(raw)
        message = str(excinfo.value)
        assert "1" in message
        assert "v3" in message
        assert "run001" in message

    def test_translate_rejects_non_array_parameter_resolution(self) -> None:
        translator = GwasMetadataTranslator()
        raw = self._minimal_raw()
        raw["parameter_resolution"] = {"name": "block_size"}
        with pytest.raises(ValueError, match="must be an array"):
            translator.translate(raw)

    def test_translate_rejects_explicit_entry_missing_source(self) -> None:
        translator = GwasMetadataTranslator()
        raw = self._minimal_raw()
        raw["parameter_resolution"] = [
            {
                "name": "block_size",
                "kind": "parameter",
                "value": 10000,
                "origin": "explicit",
            }
        ]
        with pytest.raises(ValueError, match="requires source"):
            translator.translate(raw)

    def test_translate_rejects_dangling_derived_from(self) -> None:
        translator = GwasMetadataTranslator()
        raw = self._minimal_raw()
        raw["parameter_resolution"] = [
            {
                "name": "effective",
                "kind": "parameter",
                "value": 3,
                "origin": "derived",
                "derived_from": ["min_samples"],
            }
        ]
        with pytest.raises(ValueError, match="unknown"):
            translator.translate(raw)

    def test_translate_rejects_v2_document(self) -> None:
        translator = GwasMetadataTranslator()
        raw = self._minimal_raw()
        raw["metadata_schema_version"] = 2
        with pytest.raises(ValueError, match="v3") as excinfo:
            translator.translate(raw)
        message = str(excinfo.value)
        assert "metadata_schema_version=2" in message
        assert "run001" in message

    def test_parameter_resolution_round_trips_through_metadata_get(
        self, tmp_path: pathlib.Path
    ) -> None:
        import pyarrow.fs as pa_fs

        from empiroar.results.accessors.metadata import MetadataAccessor
        from empiroar.results.engines.arrow import JsonlMetadataEngine

        raw = self._minimal_raw()
        raw["run_id"] = "resolved-run"
        raw["output_root"] = str(tmp_path)
        raw["parameter_resolution"] = [
            {
                "name": "firth_threshold",
                "kind": "parameter",
                "value": 0.0001,
                "origin": "explicit",
                "source": "cli",
            },
            {
                "name": "block_size",
                "kind": "parameter",
                "value": 1000,
                "origin": "default",
            },
            {
                "name": "consistent_test_type_p_threshold",
                "kind": "parameter",
                "value": 0.0001,
                "origin": "derived",
                "derived_from": ["firth_threshold"],
            },
            {
                "name": "genetic_data",
                "kind": "input",
                "value": "/data/cohort.roar",
                "origin": "explicit",
                "source": "python",
            },
        ]
        meta = tmp_path / "metadata"
        meta.mkdir()
        (meta / "gwas_run__resolved-run.jsonl").write_text(
            json.dumps(raw) + "\n", encoding="utf-8"
        )

        accessor = MetadataAccessor(
            JsonlMetadataEngine(
                filesystem=pa_fs.LocalFileSystem(),
                root_path=str(tmp_path),
                run_prefixes=("gwas_run__",),
            ),
            GwasMetadataTranslator(),
        )
        loaded = accessor.get("resolved-run")

        assert loaded.metadata_schema_version == 3
        assert loaded.to_dict()["parameter_resolution"] == raw["parameter_resolution"]
        assert loaded.parameter_resolution == (
            ParameterResolutionEntry(
                "firth_threshold", "parameter", 0.0001, "explicit", "cli"
            ),
            ParameterResolutionEntry("block_size", "parameter", 1000, "default"),
            ParameterResolutionEntry(
                "consistent_test_type_p_threshold",
                "parameter",
                0.0001,
                "derived",
                derived_from=("firth_threshold",),
            ),
            ParameterResolutionEntry(
                "genetic_data", "input", "/data/cohort.roar", "explicit", "python"
            ),
        )

    def test_missing_required_field_raises_type_error(self) -> None:
        translator = GwasMetadataTranslator()
        raw = self._minimal_raw()
        del raw["run_id"]
        with pytest.raises(TypeError):
            translator.translate(raw)

    def _v1_flat(self, *, schema_version: int | None = None) -> dict[str, object]:
        raw = self._minimal_raw()
        payload = raw.pop("analysis_specific")
        assert isinstance(payload, dict)
        del raw["metadata_schema_version"]
        if schema_version is not None:
            raw["metadata_schema_version"] = schema_version
        raw.update(payload)
        return raw

    def test_translate_rejects_v1_flat_document_without_version(self) -> None:
        translator = GwasMetadataTranslator()
        with pytest.raises(ValueError, match="analysis_specific") as excinfo:
            translator.translate(self._v1_flat())
        message = str(excinfo.value)
        assert "missing" in message.lower()
        assert "v3" in message
        assert "run001" in message

    def test_translate_rejects_v1_flat_document_with_version_1(self) -> None:
        translator = GwasMetadataTranslator()
        with pytest.raises(ValueError, match="analysis_specific") as excinfo:
            translator.translate(self._v1_flat(schema_version=1))
        message = str(excinfo.value)
        assert "1" in message
        assert "v3" in message
        assert "run001" in message


class TestWgrMetadataTranslator:
    def _minimal_raw(self) -> dict[str, object]:
        return {
            "metadata_schema_version": 3,
            "parameter_resolution": [],
            "analysis_type": "wgr",
            "run_id": "wgr-run-1",
            "created_at": "2024-01-01T00:00:00Z",
            "output_root": "/out/wgr",
            "duration_seconds": 2.0,
            "tool_version": "0.1.0",
            "git_commit_hash": "def",
            "machine_info": {
                "os": "linux",
                "arch": "x86_64",
                "num_cpus": 4,
                "cpu_info": "test",
                "blas_backend": "openblas",
            },
            "tags": [],
            "status": "ok",
            "analysis_specific": {
                "global_sample_intersection": {
                    "before_intersection": {"genotype": 100, "covariate": 100},
                    "per_phenotype": [
                        {"phenotype_id": "phen1", "non_null_count": 90},
                    ],
                    "intersected_count": 90,
                },
                "inputs": {
                    "output_path": "/out/wgr",
                    "genotype_file_path": "/data/gen",
                    "phenotype_file_path": "/data/pheno",
                    "covariate_file_path": "/data/cov",
                },
                "parameters": {
                    "cv_folds": 5,
                    "variants_per_block": 1000,
                    "num_threads": 2,
                    "n_covariates": 3,
                    "write_mode": "overwrite",
                },
                "phenotype_ids_processed": ["phen1"],
                "sample_set_ids": ["EUR"],
                "sample_sets": [],
            },
        }

    def test_translate_produces_wgr_run_metadata(self) -> None:
        translator = WgrMetadataTranslator()
        result = translator.translate(self._minimal_raw())
        assert isinstance(result, WgrRunMetadata)
        assert result.run_id == "wgr-run-1"

    def test_translate_coerces_nested_dataclasses(self) -> None:
        translator = WgrMetadataTranslator()
        result = translator.translate(self._minimal_raw())
        assert isinstance(result.analysis_specific.parameters, WgrParameters)
        assert isinstance(result.machine_info, MachineInfo)
        assert result.analysis_specific.parameters.cv_folds == 5

    def _sample_set_raw(self, sample_set_id: str) -> dict[str, object]:
        return {
            "sample_set_id": sample_set_id,
            "sample_count": 50,
            "intersected_sample_count": 45,
            "phenotype_sample_counts": [],
            "phenotype_results": [],
            "output_partition_root": f"/out/wgr/sample_set_id={sample_set_id}",
        }

    def test_covariate_missingness_is_typed_per_sample_set(self) -> None:
        incomplete = _incomplete_covariate_missingness_raw()
        complete = _complete_covariate_missingness_raw()
        raw = self._minimal_raw()
        analysis = raw["analysis_specific"]
        assert isinstance(analysis, dict)
        parameters = analysis["parameters"]
        assert isinstance(parameters, dict)
        parameters["allow_missing_covariates"] = True
        analysis["sample_sets"] = [
            {**self._sample_set_raw("EUR"), "covariate_missingness": incomplete},
            {**self._sample_set_raw("AFR"), "covariate_missingness": complete},
        ]

        result = WgrMetadataTranslator().translate(raw)

        assert result.analysis_specific.parameters.allow_missing_covariates is True
        eur, afr = result.analysis_specific.sample_sets
        _assert_incomplete_counts(eur.covariate_missingness)
        _assert_typed_covariate_missingness(eur.covariate_missingness, incomplete)
        _assert_typed_covariate_missingness(afr.covariate_missingness, complete)

    def test_covariate_missingness_absent_reads_as_none(self) -> None:
        raw = self._minimal_raw()
        analysis = raw["analysis_specific"]
        assert isinstance(analysis, dict)
        analysis["sample_sets"] = [self._sample_set_raw("EUR")]

        result = WgrMetadataTranslator().translate(raw)

        assert result.analysis_specific.parameters.allow_missing_covariates is None
        assert result.analysis_specific.sample_sets[0].covariate_missingness is None


def _machine_info() -> dict[str, object]:
    return {
        "os": "linux",
        "arch": "x86_64",
        "num_cpus": 4,
        "cpu_info": "test",
        "blas_backend": "openblas",
    }


def _rust_gwas_envelope() -> dict[str, object]:
    """JSON a ``serde_json::to_value`` of ``RunMetadataEnvelope<GwasRunMetadata>`` emits.

    Built from the ``#[serde]`` structs on this branch, not from a live writer.
    Optional fields that ``skip_serializing_if`` would omit are absent.
    """
    return {
        "metadata_schema_version": 3,
        "parameter_resolution": [],
        "analysis_type": "gwas",
        "run_id": "gwas-spa",
        "created_at": "2026-01-01T00:00:00Z",
        "output_root": "/out/gwas",
        "duration_seconds": 1.5,
        "tool_version": "0.1.0",
        "git_commit_hash": "abc",
        "machine_info": _machine_info(),
        "tags": [],
        "status": "ok",
        "analysis_specific": {
            "global_sample_intersection": {
                "before_intersection": {"genotype": 10, "covariate": 10},
                "per_phenotype": [],
                "intersected_count": 10,
            },
            "inputs": {
                "genetic_data_path": "/g.roar",
                "phenotype_data_path": "/pheno",
                "output_path": "/out/gwas",
            },
            "parameters": {
                "num_threads": 2,
                "block_size": 1000,
                "min_cell_count_threshold": 25,
                "firth_threshold": 0.05,
                "trait_type": "binary",
                "write_mode": "append-skip-existing",
                "chromosomes": ["chr1"],
                "consistent_test_type_across_sample_sets": False,
                "consistent_test_type_mcc_threshold": 5,
                "consistent_test_type_mac_threshold": 100,
                "consistent_test_type_p_threshold": 0.05,
                "min_effective_mac_filter": 2,
                "max_effective_mac_filter": 40,
                "spa_enabled": True,
                "spa_pthresh": 0.01,
                "fet_max_mac": 100,
                "fet_max_emcc": 3.0,
                "firth_se": "lrt",
            },
            "total_results_count": 0,
            "variants_processed_count": 0,
            "phenotype_ids_processed": [],
            "sample_set_ids": [],
            "results_file_count": 0,
            "sample_sets": [],
            "effect_allele_orientation": "alt",
            "error_summary": {
                "totals": {
                    "n_rows_with_exceptions": 0,
                    "work_units_planned": 1,
                    "work_units_with_results": 0,
                    "work_units_with_exceptions": 0,
                    "work_units_with_failures": 1,
                    "work_units_with_diagnostics": 0,
                    "exceptions_per_kind": {},
                    "failures_per_kind": {"no_results_emitted": 1},
                    "diagnostics_per_kind": {},
                },
                "failures": [
                    {
                        "work_unit": {
                            "sample_set_id": "EUR",
                            "phenotype_id": "bt",
                            "chromosome": "chr1",
                        },
                        "kind": "no_results_emitted",
                    }
                ],
            },
        },
    }


def _rust_wgr_failed_envelope() -> dict[str, object]:
    """JSON a ``serde_json::to_value`` of a failed WGR envelope emits.

    ``ErrorSummary.failures`` is the name Rust writes. The old
    ``failed_phenotypes`` / ``failure_counts`` keys are not on this document.
    """
    return {
        "metadata_schema_version": 3,
        "parameter_resolution": [],
        "analysis_type": "wgr",
        "run_id": "wgr-failed",
        "created_at": "2026-01-01T00:00:00Z",
        "output_root": "/out/wgr",
        "duration_seconds": 0.0,
        "tool_version": "0.1.0",
        "git_commit_hash": "def",
        "machine_info": _machine_info(),
        "tags": [],
        "status": "failed",
        "analysis_specific": {
            "global_sample_intersection": {
                "before_intersection": {"genotype": 0, "covariate": 0},
                "per_phenotype": [],
                "intersected_count": 0,
            },
            "inputs": {"output_path": "/out/wgr"},
            "parameters": {
                "cv_folds": 5,
                "variants_per_block": 1,
                "num_threads": 1,
                "n_covariates": 0,
                "write_mode": "error-if-exists",
                "gram_strategy": "",
            },
            "phenotype_ids_processed": [],
            "sample_set_ids": ["EUR"],
            "sample_sets": [],
            "dropped_covariates": [],
            "error_summary": {
                "totals": {
                    "n_rows_with_exceptions": 0,
                    "work_units_planned": 1,
                    "work_units_with_results": 0,
                    "work_units_with_exceptions": 0,
                    "work_units_with_failures": 1,
                    "work_units_with_diagnostics": 1,
                    "exceptions_per_kind": {},
                    "failures_per_kind": {"l0_preprocessing_failed": 1},
                    "diagnostics_per_kind": {"partial_convergence": 1},
                },
                "failures": [
                    {
                        "work_unit": {
                            "sample_set_id": "EUR",
                            "phenotype_id": "y_failed",
                        },
                        "kind": "l0_preprocessing_failed",
                        "example_detail": "Singular covariate matrix",
                    }
                ],
                "diagnostics": [
                    {
                        "work_unit": {
                            "sample_set_id": "EUR",
                            "phenotype_id": "y_caveat",
                        },
                        "kind": "partial_convergence",
                        "payload": {
                            "payload_kind": "convergence",
                            "n_non_converged_cells": 1,
                            "n_step_halving_exhausted_cells": 0,
                            "total_irls_iters": 12,
                        },
                    }
                ],
            },
        },
    }


class TestRustEnvelopePayloadFields:
    def test_gwas_spa_and_mac_filters_survive_translate(self) -> None:
        raw = json.loads(json.dumps(_rust_gwas_envelope()))
        result = GwasMetadataTranslator().translate(raw)
        parameters = result.analysis_specific.parameters
        assert parameters.spa_enabled is True
        assert parameters.min_effective_mac_filter == 2
        assert parameters.max_effective_mac_filter == 40
        assert parameters.fet_max_mac == 100
        assert parameters.fet_max_emcc == pytest.approx(3.0)
        assert parameters.spa_fisher_below_mac is None
        assert parameters.spa_pthresh == pytest.approx(0.01)
        assert parameters.firth_se == "lrt"
        assert parameters.write_mode == "append-skip-existing"
        summary = result.analysis_specific.error_summary
        assert isinstance(summary, ErrorSummary)
        assert summary.failures is not None
        assert summary.failures[0].kind == "no_results_emitted"

    @pytest.mark.parametrize(
        ("recorded", "expected"),
        [
            ({"binary_correction": "spa"}, "spa"),
            ({"binary_correction": "none", "spa_enabled": False}, "none"),
            ({"spa_enabled": True, "firth_threshold": 0.05}, "spa"),
            ({"spa_enabled": False, "firth_threshold": 0.05}, "firth"),
            ({"spa_enabled": False, "firth_threshold": 0.0}, "none"),
            (
                {"trait_type": "QT", "binary_correction": "firth"},
                "none",
            ),
        ],
    )
    def test_applied_binary_correction_reads_new_and_legacy_sidecars(
        self, recorded: dict[str, object], expected: str
    ) -> None:
        raw = json.loads(json.dumps(_rust_gwas_envelope()))
        parameters = raw["analysis_specific"]["parameters"]
        parameters.pop("spa_enabled")
        parameters.update(recorded)
        parsed = GwasMetadataTranslator().translate(raw).analysis_specific.parameters
        assert parsed.applied_binary_correction() == expected
        if "binary_correction" in recorded:
            assert (
                parsed.to_dict()["binary_correction"] == recorded["binary_correction"]
            )

    @pytest.mark.parametrize("token", ["spa_firth", "spa-firth"])
    def test_unknown_binary_correction_is_refused_like_the_rust_reader(
        self, token: str
    ) -> None:
        raw = json.loads(json.dumps(_rust_gwas_envelope()))
        raw["analysis_specific"]["parameters"]["binary_correction"] = token
        with pytest.raises(ValueError, match=token):
            GwasMetadataTranslator().translate(raw)

    def test_wgr_failures_survive_translate(self) -> None:
        raw = json.loads(json.dumps(_rust_wgr_failed_envelope()))
        result = WgrMetadataTranslator().translate(raw)
        assert result.status == "failed"
        assert result.analysis_specific.sample_sets == []
        summary = result.analysis_specific.error_summary
        assert isinstance(summary, ErrorSummary)
        assert summary.failures is not None
        failure = summary.failures[0]
        assert isinstance(failure, ErrorRecord)
        assert failure.kind == "l0_preprocessing_failed"
        assert failure.work_unit["phenotype_id"] == "y_failed"
        assert failure.example_detail == "Singular covariate matrix"
        assert summary.diagnostics is not None
        payload = summary.diagnostics[0].payload
        assert payload is not None
        assert payload["payload_kind"] == "convergence"
        assert payload["n_non_converged_cells"] == 1

    def test_a_sidecar_with_strict_ceilings_keeps_them(self) -> None:
        raw = json.loads(json.dumps(_rust_gwas_envelope()))
        analysis = raw["analysis_specific"]
        assert isinstance(analysis, dict)
        parameters = analysis["parameters"]
        assert isinstance(parameters, dict)
        del parameters["fet_max_mac"]
        del parameters["fet_max_emcc"]
        parameters.update(
            spa_fisher_below_mac=100,
            spa_fisher_below_emcc=1,
            firth_fisher_below_mac=100,
            firth_fisher_below_emcc=1,
        )
        parsed = GwasMetadataTranslator().translate(raw).analysis_specific.parameters
        assert parsed.fet_max_mac is None
        assert parsed.spa_fisher_below_mac == 100
        assert parsed.firth_fisher_below_emcc == 1
        assert parsed.to_dict()["firth_fisher_below_mac"] == 100

    def test_absent_optional_gwas_fields_keep_defaults(self) -> None:
        raw = json.loads(json.dumps(_rust_gwas_envelope()))
        analysis = raw["analysis_specific"]
        assert isinstance(analysis, dict)
        parameters = analysis["parameters"]
        assert isinstance(parameters, dict)
        for key in (
            "min_effective_mac_filter",
            "max_effective_mac_filter",
            "spa_enabled",
            "spa_pthresh",
            "fet_max_mac",
            "fet_max_emcc",
        ):
            del parameters[key]
        result = GwasMetadataTranslator().translate(raw)
        parsed = result.analysis_specific.parameters
        assert parsed.min_effective_mac_filter is None
        assert parsed.max_effective_mac_filter is None
        assert parsed.spa_enabled is False
        assert parsed.spa_pthresh == pytest.approx(0.05)
        assert parsed.fet_max_mac is None
        assert parsed.fet_max_emcc is None
        assert parsed.spa_fisher_below_mac is None
        assert "fet_max_mac" not in parsed.to_dict()
        assert "spa_fisher_below_mac" not in parsed.to_dict()
        # A sidecar written before the flag omits it, and the round trip
        # omits it again rather than writing null.
        assert parsed.binary_correction is None
        assert "binary_correction" not in parsed.to_dict()
        del parameters["firth_se"]
        assert "common_carrier_threshold" not in parameters
        absent = GwasMetadataTranslator().translate(raw)
        assert absent.analysis_specific.parameters.firth_se == "wald"
        assert absent.analysis_specific.parameters.common_carrier_threshold is None
        assert "common_carrier_threshold" not in (
            absent.analysis_specific.parameters.to_dict()
        )

    def test_absent_meta_counters_default_to_zero(self) -> None:
        fixture = (
            pathlib.Path(__file__).parent
            / "fixtures"
            / "run_metadata"
            / "meta-ivw-fe"
            / "metadata"
            / "meta_ivw_fe__fixture-completed.jsonl"
        )
        raw = json.loads(fixture.read_text())
        analysis = raw["analysis_specific"]
        assert isinstance(analysis, dict)
        keys = (
            "n_firth_se_recomputed",
            "n_firth_se_wald_fallback",
            "n_firth_se_stored_wald",
            "n_firth_se_dropped",
            "n_dropped_no_allele",
            "n_allele_mismatch",
        )
        for key in keys:
            del analysis[key]
        result = MetaMetadataTranslator().translate(raw)
        written = result.analysis_specific.to_dict()
        for key in keys:
            assert getattr(result.analysis_specific, key) == 0
            assert written[key] == 0
            assert isinstance(written[key], int)

    def test_ld_report_filter_provenance_survives_translate(self) -> None:
        raw = _ld_envelope(
            "ld",
            "ld-run-filters",
            {
                "inputs": {
                    "genetic_data_path": "/data/gen",
                    "output_path": "/out/ld/pairs.parquet",
                    "partitioned": False,
                },
                "parameters": {
                    "window_kb": 1000,
                    "window_variants": 100,
                    "window_r2": 0.0,
                    "all_by_all": True,
                    "metrics": "r2",
                    "dense_fast_path": "auto",
                    "pack_mode": "auto",
                    "r2_bound_skip": "exact",
                    "inter_chrom": False,
                    "partition_shard_rows": 0,
                    "num_threads": 4,
                    "variant_qc": {"min_maf": 0.01, "max_missing": 0.05},
                    "sample_subset": {"path": "samples.txt", "count": 3},
                    "target_chromosomes": ["chr21"],
                },
            },
        )
        result = LdReportMetadataTranslator().translate(raw)
        parameters = result.analysis_specific.parameters
        assert parameters.all_by_all is True
        assert parameters.window_r2 == 0.0
        assert isinstance(parameters.variant_qc, LdVariantQcParameters)
        assert parameters.variant_qc.min_maf == pytest.approx(0.01)
        assert parameters.variant_qc.max_missing == pytest.approx(0.05)
        assert parameters.variant_qc.min_mac is None
        assert isinstance(parameters.sample_subset, LdSampleSubsetProvenance)
        assert parameters.sample_subset.path == "samples.txt"
        assert parameters.sample_subset.count == 3
        assert parameters.target_chromosomes == ["chr21"]
        assert "sample_ids" not in raw["analysis_specific"]["parameters"]

    def test_variant_qc_reader_accepts_the_old_sidecar_keys(self) -> None:
        thresholds = from_dict(
            VariantQcThresholdsMetadata,
            {
                "variant_list_filter_present": True,
                "max_missingness": 0.05,
                "variant_list_filter_source": "file",
                "variant_list_filter_variant_count": 12,
            },
        )
        assert thresholds.max_missing == pytest.approx(0.05)
        assert thresholds.variant_list_present is True
        assert thresholds.variant_list_source == "file"
        assert thresholds.variant_list_variant_count == 12
        written = thresholds.to_dict()
        assert written["max_missing"] == pytest.approx(0.05)
        assert "max_missingness" not in written
        assert written["variant_list_present"] is True
        assert "variant_list_filter_present" not in written

        stats = from_dict(
            VariantQcFilterStatsMetadata,
            {
                "total_input": 4,
                "passed": 3,
                "rejected_by_min_mac": 0,
                "rejected_by_max_mac": 0,
                "rejected_by_min_maf": 0,
                "rejected_by_max_maf": 0,
                "rejected_by_max_missingness": 1,
            },
        )
        assert stats.rejected_by_max_missing == 1
        assert stats.to_dict()["rejected_by_max_missing"] == 1

        grm = from_dict(
            GrmParameters,
            {
                "sample_set_id": "all",
                "block_size": 100,
                "compute_mode": "dense",
                "min_maf": 0.01,
                "max_missing_rate": 0.3,
                "num_screen_markers": 10,
                "screen_seed": 1,
                "band_size": 64,
                "grm_band_rows": 64,
                "set_diagonal_one": False,
                "output_formats": ["dense"],
                "num_threads": 1,
            },
        )
        assert grm.max_missing == pytest.approx(0.3)
        assert "max_missing_rate" not in grm.to_dict()
        assert grm.to_dict()["max_missing"] == pytest.approx(0.3)

    def test_pca_filter_provenance_survives_translate(self) -> None:
        raw = {
            "metadata_schema_version": 3,
            "parameter_resolution": [],
            "analysis_type": "pca",
            "run_id": "pca-filters",
            "created_at": "2024-01-01T00:00:00Z",
            "output_root": "/out/pca",
            "duration_seconds": 1.0,
            "tool_version": "0.1.0",
            "git_commit_hash": "abc",
            "machine_info": {
                "os": "linux",
                "arch": "x86_64",
                "num_cpus": 4,
                "cpu_info": "test",
                "blas_backend": "openblas",
            },
            "tags": [],
            "status": "ok",
            "analysis_specific": {
                "inputs": {
                    "genetic_data_path": "/data/gen",
                    "output_path": "/out/pca",
                    "sample_list_path": "/cohort-a.txt",
                    "sample_list_count": 2,
                    "chromosomes": ["chr21"],
                    "variant_list_path": "/variants.txt",
                    "variant_list_count": 9,
                },
                "parameters": {
                    "k": 10,
                    "sample_set_id": "all_samples",
                    "block_size": 1024,
                    "solver": "exact",
                    "oversampling": 0,
                    "power_iterations": None,
                    "missingness": "mean_impute",
                    "score_scaling": "scaled",
                    "loadings": False,
                    "gram_free": None,
                    "max_gram_gb": 8.0,
                    "seed": 1,
                    "num_threads": 4,
                    "write_mode": "append-skip-existing",
                },
            },
        }
        result = PcaMetadataTranslator().translate(raw)
        inputs = result.analysis_specific.inputs
        assert isinstance(inputs, PcaInputs)
        assert inputs.sample_list_path == "/cohort-a.txt"
        assert inputs.sample_list_count == 2
        assert inputs.variant_list_path == "/variants.txt"
        assert inputs.variant_list_count == 9
        assert inputs.chromosomes == ["chr21"]
        assert result.analysis_specific.parameters.write_mode == "append-skip-existing"
        assert "sample_ids" not in raw["analysis_specific"]["inputs"]

    def test_pca_project_and_grm_reference_filters_survive_translate(self) -> None:
        project = PcaProjectMetadataTranslator().translate(
            {
                "metadata_schema_version": 3,
                "parameter_resolution": [],
                "analysis_type": "pca-project",
                "run_id": "project-filters",
                "created_at": "2024-01-01T00:00:00Z",
                "output_root": "/out/project",
                "duration_seconds": 1.0,
                "tool_version": "0.1.0",
                "git_commit_hash": "abc",
                "machine_info": {
                    "os": "linux",
                    "arch": "x86_64",
                    "num_cpus": 4,
                    "cpu_info": "test",
                    "blas_backend": "openblas",
                },
                "tags": [],
                "status": "ok",
                "analysis_specific": {
                    "inputs": {
                        "genetic_data_path": "/query",
                        "loadings_path": "/loadings",
                        "output_path": "/out/project",
                        "sample_list_path": "/query-a.txt",
                        "sample_list_count": 1,
                        "reference_sample_list_path": "/ref-a.txt",
                        "reference_sample_list_count": 4,
                    },
                    "parameters": {
                        "sample_set_id": "all_samples",
                        "block_size": 1024,
                        "num_threads": 2,
                        "write_mode": "overwrite",
                    },
                },
            },
        )
        assert isinstance(project.analysis_specific.inputs, PcaProjectInputs)
        assert (
            project.analysis_specific.inputs.reference_sample_list_path == "/ref-a.txt"
        )
        assert project.analysis_specific.inputs.reference_sample_list_count == 4
        assert project.analysis_specific.parameters.write_mode == "overwrite"

        grm = GrmMetadataTranslator().translate(
            {
                "metadata_schema_version": 3,
                "parameter_resolution": [],
                "analysis_type": "grm",
                "run_id": "grm-filters",
                "created_at": "2024-01-01T00:00:00Z",
                "output_root": "/out/grm",
                "duration_seconds": 1.0,
                "tool_version": "0.1.0",
                "git_commit_hash": "abc",
                "machine_info": {
                    "os": "linux",
                    "arch": "x86_64",
                    "num_cpus": 4,
                    "cpu_info": "test",
                    "blas_backend": "openblas",
                },
                "tags": [],
                "status": "failed",
                "analysis_specific": {
                    "inputs": {
                        "genetic_data_path": "/data/gen",
                        "output_path": "/out/grm",
                        "sample_list_path": "/cohort.txt",
                        "sample_list_count": 3,
                        "chromosomes": ["chr22"],
                        "variant_list_path": "/vars-a.txt",
                        "variant_list_count": 5,
                    },
                    "parameters": {
                        "sample_set_id": "all_samples",
                        "block_size": 1024,
                        "compute_mode": "exact",
                        "min_maf": 0.01,
                        "max_missing": 0.1,
                        "num_screen_markers": 0,
                        "screen_seed": 1,
                        "band_size": 0,
                        "grm_band_rows": 0,
                        "set_diagonal_one": False,
                        "output_formats": ["square"],
                        "num_threads": 2,
                        "write_mode": "error-if-exists",
                    },
                },
            },
        )
        assert isinstance(grm.analysis_specific.inputs, GrmInputs)
        assert grm.analysis_specific.inputs.sample_list_count == 3
        assert grm.analysis_specific.inputs.variant_list_path == "/vars-a.txt"
        assert grm.analysis_specific.inputs.chromosomes == ["chr22"]
        assert grm.status == "failed"
        assert grm.analysis_specific.parameters.write_mode == "error-if-exists"

    @staticmethod
    def _pca_envelope(inputs: dict[str, object]) -> dict[str, object]:
        return {
            "metadata_schema_version": 3,
            "parameter_resolution": [],
            "analysis_type": "pca",
            "run_id": "pca-prune-root",
            "created_at": "2024-01-01T00:00:00Z",
            "output_root": "/out/pca",
            "duration_seconds": 1.0,
            "tool_version": "0.1.0",
            "git_commit_hash": "abc",
            "machine_info": {
                "os": "linux",
                "arch": "x86_64",
                "num_cpus": 4,
                "cpu_info": "test",
                "blas_backend": "openblas",
            },
            "tags": [],
            "status": "ok",
            "analysis_specific": {
                "inputs": inputs,
                "parameters": {
                    "k": 2,
                    "sample_set_id": "all_samples",
                    "block_size": 10000,
                    "solver": "exact",
                    "oversampling": 20,
                    "power_iterations": None,
                    "missingness": "mean-impute",
                    "score_scaling": "scaled",
                    "loadings": False,
                    "gram_free": None,
                    "max_gram_gb": 8.0,
                    "seed": 0,
                    "num_threads": 4,
                    "write_mode": "error-if-exists",
                },
            },
        }

    def test_pca_variant_list_sources_parse_into_provenance_records(self) -> None:
        source = {
            "kind": "prune_root",
            "path": "/out/prune",
            "partition_sample_set_id": "all_samples",
            "owner_run_ids": ["prune-a"],
            "resolved_file_count": 2,
            "id_count": 21,
            "id_digest": "0123456789abcdef",
        }
        raw_inputs: dict[str, object] = {
            "genetic_data_path": "/data/cohort.roar",
            "output_path": "/out/pca",
            "variant_list_path": "/out/prune",
            "variant_list_count": 21,
            "variant_list_sources": [source],
        }
        result = PcaMetadataTranslator().translate(self._pca_envelope(raw_inputs))
        inputs = result.analysis_specific.inputs
        assert isinstance(inputs, PcaInputs)
        assert inputs.variant_list_path == "/out/prune"
        assert inputs.variant_list_count == 21
        (entry,) = inputs.variant_list_sources
        assert isinstance(entry, VariantListSourceProvenance)
        assert entry.kind == "prune_root"
        assert entry.partition_sample_set_id == "all_samples"
        assert entry.owner_run_ids == ("prune-a",)
        assert entry.resolved_file_count == 2
        assert entry.id_count == 21
        assert entry.analysis_sample_set_id is None
        assert inputs.to_dict() == raw_inputs

    def test_inputs_written_before_variant_list_sources_read_as_empty(self) -> None:
        raw_inputs: dict[str, object] = {
            "genetic_data_path": "/data/cohort.roar",
            "output_path": "/out/pca",
            "variant_list_path": "/variants.txt",
            "variant_list_count": 9,
        }
        result = PcaMetadataTranslator().translate(self._pca_envelope(raw_inputs))
        inputs = result.analysis_specific.inputs
        assert isinstance(inputs, PcaInputs)
        assert inputs.variant_list_sources == ()
        assert inputs.to_dict() == raw_inputs

    def test_grm_variant_list_sources_parse_into_provenance_records(self) -> None:
        source = {
            "kind": "prune_partition",
            "path": "/out/prune/sample_set_id=EUR",
            "partition_sample_set_id": "EUR",
            "owner_run_ids": ["prune-a", "prune-b"],
            "resolved_file_count": 22,
            "id_count": 48311,
            "id_digest": "00c4e1f2a9b8d7e6",
        }
        inputs = from_dict(
            GrmInputs,
            {
                "genetic_data_path": "/data/cohort.roar",
                "output_path": "/out/grm",
                "variant_list_sources": [source],
            },
        )
        assert isinstance(inputs, GrmInputs)
        (entry,) = inputs.variant_list_sources
        assert isinstance(entry, VariantListSourceProvenance)
        assert entry.kind == "prune_partition"
        assert entry.owner_run_ids == ("prune-a", "prune-b")
        assert inputs.to_dict()["variant_list_sources"] == [source]


class TestPhenoAssocMetadataTranslator:
    def _minimal_raw(self) -> dict[str, object]:
        return {
            "metadata_schema_version": 3,
            "parameter_resolution": [],
            "analysis_type": "pheno_assoc",
            "run_id": "pheno-run-1",
            "created_at": "2024-01-01T00:00:00Z",
            "output_root": "/out/pwas",
            "duration_seconds": 3.5,
            "tool_version": "0.1.0",
            "git_commit_hash": "abc",
            "machine_info": {
                "os": "linux",
                "arch": "aarch64",
                "num_cpus": 8,
                "cpu_info": "test",
                "blas_backend": "Accelerate",
            },
            "resource_profile": {
                "mem_resident_min_gib": 1.0,
                "mem_resident_max_gib": 4.0,
                "mem_resident_mean_gib": 2.0,
                "cpu_min_pct": 5.0,
                "cpu_max_pct": 700.0,
                "cpu_mean_pct": 300.0,
            },
            "tags": ["ci"],
            "analysis_specific": {
                "inputs": {
                    "predictor_data_path": "/olink",
                    "response_data_path": "/pheno",
                    "output_path": "/out/pwas",
                    "covariate_data_path": "/cov",
                },
                "parameters": {
                    "num_threads": 8,
                    "block_size": 512,
                    "min_samples": 3,
                    "normalize_predictors": False,
                    "normalize_responses": True,
                    "logistic_ols_fallback": True,
                    "write_mode": "error-if-exists",
                    "sample_id_column": "person_id",
                    "covariate_list": ["age", "sex"],
                },
                "total_results_count": 6,
                "n_predictors": 3,
                "n_responses": 2,
                "sample_set_ids": ["all_samples"],
                "sample_sets": [
                    {
                        "sample_set_id": "all_samples",
                        "intersected_sample_count": 100,
                        "covariate_valid_sample_count": 98,
                        "n_predictors": 3,
                        "n_responses": 2,
                        "n_covariates": 2,
                        "results_count": 6,
                        "output_partition_root": "/out/pwas/sample_set_id=all_samples",
                        "pair_model_counts": {"linear": 3, "logistic": 3},
                    }
                ],
                "timing": {
                    "total_seconds": 3.5,
                    "load_seconds": 1.0,
                    "fit_seconds": 2.0,
                    "write_seconds": 0.5,
                },
                "exception_summary": {
                    "n_rows_with_exceptions": 2,
                    "work_units_with_failures": 1,
                    "exceptions_per_kind": {"logistic_ols_fallback": 2},
                },
            },
        }

    def test_translate_produces_pheno_assoc_run_metadata(self) -> None:
        translator = PhenoAssocMetadataTranslator()
        result = translator.translate(self._minimal_raw())
        assert isinstance(result, PhenoAssocRunMetadata)
        assert result.run_id == "pheno-run-1"
        assert result.duration_seconds == pytest.approx(3.5)
        assert result.metadata_schema_version == 3
        assert result.status == "ok"

    def test_translate_coerces_nested_dataclasses(self) -> None:
        translator = PhenoAssocMetadataTranslator()
        result = translator.translate(self._minimal_raw())
        assert isinstance(result.machine_info, MachineInfo)
        assert isinstance(result.resource_profile, ResourceProfileSummary)
        assert result.resource_profile.mem_resident_max_gib == pytest.approx(4.0)
        assert isinstance(result.analysis_specific, PhenoAssocAnalysisMetadata)
        assert isinstance(result.analysis_specific.parameters, PhenoAssocParameters)
        assert result.analysis_specific.sample_sets[0].pair_model_counts.linear == 3

    def test_self_covariate_exclusions_are_read_when_present(self) -> None:
        """The Rust writer omits the key when nothing collided, so the reader
        must distinguish "not present" from "present and empty"."""
        translator = PhenoAssocMetadataTranslator()

        raw = self._minimal_raw()
        raw["analysis_specific"]["self_covariate_exclusions"] = {"bmi": "bmi"}
        result = translator.translate(raw)
        assert result.analysis_specific.self_covariate_exclusions == {"bmi": "bmi"}

        # A sidecar written before self-covariate exclusion existed must still
        # parse, and must not claim the run was checked and found clean.
        legacy = translator.translate(self._minimal_raw())
        assert legacy.analysis_specific.self_covariate_exclusions is None

    def test_per_axis_normalize_flags_are_read_independently(self) -> None:
        translator = PhenoAssocMetadataTranslator()
        result = translator.translate(self._minimal_raw())
        assert result.analysis_specific.parameters.normalize_predictors is False
        assert result.analysis_specific.parameters.normalize_responses is True

    def test_legacy_run_wide_normalize_flag_applies_to_both_axes(self) -> None:
        """A sidecar predating the per-axis split recorded one ``normalize``
        flag that z-scored both axes, so it must be read onto both. Leaving the
        per-axis fields ``None`` would make such a run indistinguishable from
        one that recorded nothing, though the flag defaulted to on."""
        translator = PhenoAssocMetadataTranslator()

        for legacy in (True, False):
            raw = self._minimal_raw()
            parameters = raw["analysis_specific"]["parameters"]
            del parameters["normalize_predictors"]
            del parameters["normalize_responses"]
            parameters["normalize"] = legacy

            parsed = translator.translate(raw).analysis_specific.parameters
            assert parsed.normalize_predictors is legacy
            assert parsed.normalize_responses is legacy
            # Sibling parameters must survive the legacy path untouched.
            assert parsed.block_size == 512
            assert parsed.write_mode == "error-if-exists"

    def test_absent_normalize_keys_stay_none(self) -> None:
        """Neither the per-axis keys nor the legacy one: report ``None`` rather
        than claiming the axes were left un-normalized."""
        translator = PhenoAssocMetadataTranslator()
        raw = self._minimal_raw()
        parameters = raw["analysis_specific"]["parameters"]
        del parameters["normalize_predictors"]
        del parameters["normalize_responses"]

        parsed = translator.translate(raw).analysis_specific.parameters
        assert parsed.normalize_predictors is None
        assert parsed.normalize_responses is None

    def test_normalize_resolution_leaves_the_caller_dict_untouched(self) -> None:
        """The legacy fallback is resolved before construction, so the raw dict a
        caller handed in must not be mutated as a side effect."""
        translator = PhenoAssocMetadataTranslator()
        raw = self._minimal_raw()
        parameters = raw["analysis_specific"]["parameters"]
        del parameters["normalize_predictors"]
        del parameters["normalize_responses"]
        parameters["normalize"] = True

        translator.translate(raw)
        assert "normalize_predictors" not in parameters
        assert "normalize_responses" not in parameters

    def test_parameters_are_genuinely_immutable(self) -> None:
        """``PhenoAssocParameters`` is frozen, and construction never rewrites a
        field.

        The frozen guarantee is only real if nothing inside the class bypasses
        it. The value object must not back-fill the per-axis fields, for
        example through ``object.__setattr__`` in ``__post_init__``. Constructing
        directly with the legacy flag and only the legacy flag must therefore
        leave the axes exactly as passed -- resolution is the translator's job,
        not the value object's.
        """
        direct = PhenoAssocParameters(
            num_threads=1,
            block_size=1,
            min_samples=1,
            logistic_ols_fallback=False,
            write_mode="overwrite",
            sample_id_column="person_id",
            normalize=True,
        )
        assert direct.normalize_predictors is None
        assert direct.normalize_responses is None

        with pytest.raises((AttributeError, TypeError)):
            direct.normalize_predictors = False  # type: ignore[misc]
        assert direct.normalize_predictors is None

        # And the resolved value a reader actually gets is still frozen.
        translator = PhenoAssocMetadataTranslator()
        raw = self._minimal_raw()
        parameters = raw["analysis_specific"]["parameters"]
        del parameters["normalize_predictors"]
        del parameters["normalize_responses"]
        parameters["normalize"] = True

        parsed = translator.translate(raw).analysis_specific.parameters
        assert parsed.normalize_predictors is True
        with pytest.raises((AttributeError, TypeError)):
            parsed.normalize_predictors = False  # type: ignore[misc]
        assert parsed.normalize_predictors is True

    def test_a_synthesized_normalize_value_is_distinguishable(self) -> None:
        """A consumer must be able to tell a value derived from the run-wide
        ``normalize`` flag from one the run recorded per axis: the flag itself is
        carried through, and is non-``None`` exactly when derivation happened."""
        translator = PhenoAssocMetadataTranslator()

        recorded = translator.translate(
            self._minimal_raw()
        ).analysis_specific.parameters
        assert recorded.normalize is None, "a per-axis sidecar records no legacy flag"

        raw = self._minimal_raw()
        parameters = raw["analysis_specific"]["parameters"]
        del parameters["normalize_predictors"]
        del parameters["normalize_responses"]
        parameters["normalize"] = True
        synthesized = translator.translate(raw).analysis_specific.parameters
        assert synthesized.normalize is True
        assert synthesized.normalize_predictors is True

    def test_per_axis_key_wins_over_the_legacy_flag(self) -> None:
        """A recorded per-axis value must never be overwritten by the run-wide
        flag, which is only ever a fallback for an axis the document omits."""
        translator = PhenoAssocMetadataTranslator()
        raw = self._minimal_raw()
        parameters = raw["analysis_specific"]["parameters"]
        # `normalize_predictors` stays False, `normalize_responses` stays True.
        parameters["normalize"] = True

        parsed = translator.translate(raw).analysis_specific.parameters
        assert parsed.normalize_predictors is False
        assert parsed.normalize_responses is True

    def test_n_self_pairs_skipped_is_read_when_present(self) -> None:
        """The Rust writer omits the key when no pair was skipped, so absent
        must not be reported as "checked, skipped none"."""
        translator = PhenoAssocMetadataTranslator()

        raw = self._minimal_raw()
        raw["analysis_specific"]["n_self_pairs_skipped"] = 2
        result = translator.translate(raw)
        assert result.analysis_specific.n_self_pairs_skipped == 2

        legacy = translator.translate(self._minimal_raw())
        assert legacy.analysis_specific.n_self_pairs_skipped is None

    def test_row_count_identity_uses_the_visited_response_axis(self) -> None:
        """``total_results_count`` and ``n_self_pairs_skipped`` are both tallied
        over visited pairs, so the identity is against ``n_responses_fit``. This
        payload is a resume: 3 predictors x 3 requested responses of which 1 was
        visited, 1 diagonal skipped => 2 rows. The requested axis predicts 8."""
        translator = PhenoAssocMetadataTranslator()
        raw = self._minimal_raw()
        analysis_raw = raw["analysis_specific"]
        analysis_raw["n_predictors"] = 3
        analysis_raw["n_responses"] = 3
        analysis_raw["n_responses_fit"] = 1
        analysis_raw["n_self_pairs_skipped"] = 1
        analysis_raw["total_results_count"] = 2

        analysis = translator.translate(raw).analysis_specific
        assert analysis.n_responses_fit == 1
        assert (
            analysis.total_results_count
            == analysis.n_predictors * analysis.n_responses_fit
            - analysis.n_self_pairs_skipped
        )
        assert (
            analysis.total_results_count
            != analysis.n_predictors * analysis.n_responses
            - analysis.n_self_pairs_skipped
        )

    def test_n_responses_fit_stays_none_when_absent(self) -> None:
        """A sidecar written before the field existed did not record the visited
        axis, so it must read as ``None`` rather than silently restating the
        requested axis — a consumer has to be able to tell the identity is
        unverifiable."""
        translator = PhenoAssocMetadataTranslator()
        analysis = translator.translate(self._minimal_raw()).analysis_specific
        assert analysis.n_responses_fit is None
        assert analysis.sample_sets[0].n_responses_fit is None

    def test_covariate_missingness_is_typed_per_sample_set(self) -> None:
        incomplete = _incomplete_covariate_missingness_raw()
        complete = _complete_covariate_missingness_raw()
        raw = self._minimal_raw()
        analysis_raw = raw["analysis_specific"]
        analysis_raw["parameters"]["allow_missing_covariates"] = True
        (all_samples,) = analysis_raw["sample_sets"]
        analysis_raw["sample_sets"] = [
            {**all_samples, "covariate_missingness": incomplete},
            {**all_samples, "sample_set_id": "EUR", "covariate_missingness": complete},
        ]

        analysis = PhenoAssocMetadataTranslator().translate(raw).analysis_specific

        assert analysis.parameters.allow_missing_covariates is True
        first, second = analysis.sample_sets
        _assert_incomplete_counts(first.covariate_missingness)
        _assert_typed_covariate_missingness(first.covariate_missingness, incomplete)
        _assert_typed_covariate_missingness(second.covariate_missingness, complete)

    def test_covariate_missingness_absent_reads_as_none(self) -> None:
        analysis = (
            PhenoAssocMetadataTranslator()
            .translate(self._minimal_raw())
            .analysis_specific
        )
        assert analysis.parameters.allow_missing_covariates is None
        assert analysis.sample_sets[0].covariate_missingness is None


class TestPairwiseMrMetadataTranslator:
    def _minimal_raw(self) -> dict[str, object]:
        return {
            "metadata_schema_version": 3,
            "parameter_resolution": [],
            "analysis_type": "causal_pairwise_mr",
            "run_id": "mr-run-1",
            "created_at": "2024-01-01T00:00:00Z",
            "output_root": "/out/mr",
            "duration_seconds": 1.5,
            "tool_version": "0.1.0",
            "git_commit_hash": "abc",
            "machine_info": {
                "os": "linux",
                "arch": "x86_64",
                "num_cpus": 4,
                "cpu_info": "test",
                "blas_backend": "openblas",
            },
            "tags": [],
            "analysis_specific": {
                "inputs": {
                    "exposure_ids": ["exp"],
                    "outcome_ids": ["out"],
                    "n_traits": 2,
                    "n_pairs_planned": 2,
                    "output_path": "/out/mr",
                    "trait_correlation_supplied": False,
                    "ld_consulted": False,
                },
                "parameters": {
                    "methods": ["ivw_fe"],
                    "pair_policy": "full_grid",
                    "num_threads": 1,
                    "write_mode": "error-if-exists",
                    "instrument_p_threshold": 5e-8,
                    "chromosomes": None,
                    "output_min_p": 1e-300,
                    "weak_instrument_f_threshold": 10.0,
                    "trait_correlation_floor": None,
                    "trait_correlation_floor_rejected": False,
                    "decline_recording": "counts",
                },
                "outputs": {
                    "estimate_rows": 1,
                    "instrument_rows": 1,
                    "staged_files": 1,
                },
                "counts": {
                    "estimates": 1,
                    "failed_fits": 0,
                    "caveated_fits": 0,
                    "declined": 0,
                    "self_pairs_skipped": 1,
                    "failed_exposures": 0,
                    "exposures_without_instruments": 0,
                    "pairs_abandoned": 0,
                },
                "timing": {
                    "total_seconds": 1.5,
                    "fit_seconds": 1.0,
                    "write_seconds": 0.5,
                },
                "error_summary": {
                    "totals": {
                        "n_rows_with_exceptions": 0,
                        "work_units_planned": 2,
                        "work_units_with_results": 2,
                        "work_units_with_exceptions": 0,
                        "work_units_with_failures": 0,
                        "work_units_with_diagnostics": 0,
                        "exceptions_per_kind": {},
                        "failures_per_kind": {},
                        "diagnostics_per_kind": {},
                    }
                },
            },
        }

    def test_translate_produces_pairwise_mr_run_metadata(self) -> None:
        translator = PairwiseMrMetadataTranslator()
        result = translator.translate(self._minimal_raw())
        assert isinstance(result, PairwiseMrRunMetadata)
        assert result.run_id == "mr-run-1"
        assert result.metadata_schema_version == 3
        assert result.status == "ok"

    def test_translate_nests_the_native_counts_record(self) -> None:
        raw = self._minimal_raw()
        result = PairwiseMrMetadataTranslator().translate(raw)

        counts = result.analysis_specific.counts
        assert isinstance(counts, _ext.PairwiseMrCounts)
        assert counts.estimates == 1
        assert counts.self_pairs_skipped == 1

        # The counts payload round-trips through the canonical wire shape.
        assert (
            result.to_dict()["analysis_specific"]["counts"]
            == raw["analysis_specific"]["counts"]
        )


def _ld_envelope(
    analysis_type: str, run_id: str, payload: dict[str, object]
) -> dict[str, object]:
    return {
        "metadata_schema_version": 3,
        "parameter_resolution": [],
        "analysis_type": analysis_type,
        "run_id": run_id,
        "created_at": "2024-01-01T00:00:00Z",
        "output_root": "/out/ld",
        "duration_seconds": 1.5,
        "tool_version": "0.1.0",
        "git_commit_hash": "abc",
        "machine_info": {
            "os": "linux",
            "arch": "x86_64",
            "num_cpus": 4,
            "cpu_info": "test",
            "blas_backend": "openblas",
        },
        "tags": [],
        "status": "ok",
        "analysis_specific": payload,
    }


# Canonical wire payloads for the LD/MR analysis_specific nests: every engine
# field present, so the native records' `to_dict` must reproduce them exactly.
_LD_REPORT_SUMMARY: dict[str, object] = {
    "window_kb": 500,
    "window_variants": 100,
    "window_r2": 0.2,
    "window_dprime": None,
    "window_dprime_minor": None,
    "window_dprime_signed": None,
    "metrics": "r2",
    "dense_fast_path": "on",
    "dense_fast_path_enabled": True,
    "pack_mode": "all",
    "sample_count_for_ld": 50,
    "total_input": 40,
    "total_dropped_qc": 5,
    "total_qc_pass": 35,
    "total_pairs": 3,
    "total_unique_variants": 9,
    "total_comparisons": 27,
    "total_r2_bound_skipped": 4,
    "r2_bound_skip": "exact",
    "index_variants_requested": 0,
    "index_variants_matched": 0,
    "index_variants_missing": [],
    "per_chromosome": [
        {
            "chromosome": "chr1",
            "input": 40,
            "qc_pass": 35,
            "dropped_qc": 5,
            "pairs_emitted": 3,
            "unique_variants": 9,
            "comparisons": 27,
            "dense_packed_pairs": 5,
            "dense_packed_missing_pairs": 2,
            "bitset_missing_pairs": 1,
            "sparse_pairs": 19,
            "r2_bound_skipped": 4,
        }
    ],
    "elapsed_seconds": 0.5,
    "package_version": "0.0.0",
    "skipped_partitions": 0,
}

_LD_PRUNE_SAMPLE_SET: dict[str, object] = {
    "sample_set_id": "EUR",
    "r2_threshold": 0.1,
    "window_kb": 500,
    "window_variants": 50,
    "prune_mode": "greedy",
    "prune_batch_size": 0,
    "prune_prefetch_depth": 0,
    "prune_decode_width": 0,
    "prune_tile_blocks": 0,
    "prune_tile_halo_blocks": 0,
    "prune_wave_blocks": 0,
    "dense_fast_path": "on",
    "dense_fast_path_enabled": True,
    "tie_break": "lower_position",
    "source_path": "/data/eur.roar",
    "sample_count_for_ld": 30,
    "variant_qc": {"min_maf": 0.05},
    "total_input": 200,
    "total_qc_pass": 180,
    "total_kept": 60,
    "total_pruned": 120,
    "per_chromosome": [
        [
            "chr21",
            {
                "input": 200,
                "qc_pass": 180,
                "kept": 60,
                "pruned": 120,
                "comparisons": 1500,
                "skipped_dead": 30,
                "dense_packed_variants": 170,
                "dense_packed_pairs": 1200,
                "dense_packed_missing_pairs": 100,
                "sparse_pairs": 200,
                "miss_bitset_variants": 10,
                "bitset_missing_pairs": 50,
                "rounds": 3,
                "r2_bound_skipped": 5,
                # The write receipts this run's chromosome actually wrote,
                # relative to the envelope's output_root (empty when nothing
                # was written / on older payloads).
                "prune_in_path": "sample_set_id=EUR/chrom=chr21/prune.in",
                "prune_out_path": "sample_set_id=EUR/chrom=chr21/prune.out",
                "clusters_path": "sample_set_id=EUR/chrom=chr21/clusters.tsv",
            },
        ]
    ],
    "elapsed_seconds": 1.5,
    "package_version": "0.0.0-fixture",
    "pruned_at_utc": "2026-01-01T00:00:01Z",
}

_LD_CLUMP_UNIT: dict[str, object] = {
    "sample_set_id": "EUR",
    "phenotype_id": "phen1",
    "clump_p1": 1e-4,
    "clump_p2": 1e-2,
    "clump_r2": 0.5,
    "clump_kb": 250,
    "clump_mode": "greedy",
    "sample_count_for_ld": 100,
    "significant_records": 6,
    "panel_matched_variants": 5,
    "working_set_variants": 5,
    "num_clumps": 2,
    "sum_in_window_candidates": 4,
    "num_members": 3,
    "num_unassigned": 1,
    "total_comparisons": 10,
    "r2_bound_skipped": 2,
    "elapsed_seconds": 0.2,
    "package_version": "0.0.0",
    "clumped_at_utc": "2024-01-01T00:00:00Z",
    "parquet_path": "EUR__phen1.clumps.parquet",
}


class TestLdReportMetadataTranslator:
    def _minimal_raw(self) -> dict[str, object]:
        return _ld_envelope(
            "ld",
            "ld-run-1",
            {
                "inputs": {
                    "genetic_data_path": "/data/gen",
                    "output_path": "/out/ld/pairs.parquet",
                    "partitioned": False,
                },
                "parameters": {
                    "window_kb": 1000,
                    "window_variants": 100,
                    "metrics": "r2",
                    "dense_fast_path": "auto",
                    "pack_mode": "auto",
                    "r2_bound_skip": "exact",
                    "inter_chrom": False,
                    "partition_shard_rows": 0,
                    "num_threads": 4,
                },
            },
        )

    def test_translate_produces_ld_report_run_metadata(self) -> None:
        result = LdReportMetadataTranslator().translate(self._minimal_raw())
        assert isinstance(result, LdReportRunMetadata)
        assert result.run_id == "ld-run-1"
        assert result.metadata_schema_version == 3
        assert result.status == "ok"
        assert isinstance(result.analysis_specific.inputs, LdReportInputs)
        assert isinstance(result.analysis_specific.parameters, LdReportParameters)
        assert result.analysis_specific.parameters.window_kb == 1000

    def test_translate_nests_native_records_and_round_trips_the_payload(
        self,
    ) -> None:
        raw = self._minimal_raw()
        raw["analysis_specific"]["summary"] = _LD_REPORT_SUMMARY
        result = LdReportMetadataTranslator().translate(raw)

        summary = result.analysis_specific.summary
        assert isinstance(summary, _ext.LdReportSummary)
        assert type(summary.per_chromosome[0]) is _ext.LdChromosomeStats
        assert summary.metrics == "r2"

        # The nested payload round-trips through the canonical wire shape.
        assert summary.to_dict() == _LD_REPORT_SUMMARY
        assert result.to_dict()["analysis_specific"]["summary"] == _LD_REPORT_SUMMARY

    def test_to_dict_omits_absent_optionals_and_keeps_explicit_nulls(self) -> None:
        # `summary` is omitted-when-none: an envelope that carried no summary
        # key serializes without one.
        result = LdReportMetadataTranslator().translate(self._minimal_raw())
        assert "summary" not in result.to_dict()["analysis_specific"]

        # A plain (non-omitted) optional keeps its explicit null.
        raw = self._minimal_raw()
        raw["analysis_specific"]["parameters"]["target_chromosomes"] = None
        result = LdReportMetadataTranslator().translate(raw)
        assert (
            result.to_dict()["analysis_specific"]["parameters"]["target_chromosomes"]
            is None
        )

    def test_translate_ignores_future_envelope_keys(self) -> None:
        raw = self._minimal_raw()
        raw["tool_name"] = "ld"
        raw["artifacts"] = [{"kind": "parquet", "path": "pairs.parquet"}]
        raw["parent"] = {"run_id": "parent-run"}
        result = LdReportMetadataTranslator().translate(raw)
        assert result.run_id == "ld-run-1"

        # Version 2 does not load. A v3 document with the report does.
        raw["metadata_schema_version"] = 2
        with pytest.raises(ValueError, match="2"):
            LdReportMetadataTranslator().translate(raw)


class TestLdPruneMetadataTranslator:
    def _minimal_raw(self) -> dict[str, object]:
        return _ld_envelope(
            "ld-prune",
            "prune-run-1",
            {
                "inputs": {
                    "genetic_data_path": "/data/gen",
                    "output_dir": "/out/prune",
                },
                "parameters": {
                    "r2_threshold": 0.1,
                    "window_kb": 250,
                    "window_variants": 100,
                    "prune_mode": "parallel",
                    "dense_fast_path": "auto",
                    "pack_mode": "auto",
                    "r2_bound_skip": "exact",
                    "num_threads": 4,
                },
                "sample_sets": [],
            },
        )

    def test_translate_produces_ld_prune_run_metadata(self) -> None:
        result = LdPruneMetadataTranslator().translate(self._minimal_raw())
        assert isinstance(result, LdPruneRunMetadata)
        assert result.run_id == "prune-run-1"
        assert isinstance(result.analysis_specific.inputs, LdPruneInputs)
        assert isinstance(result.analysis_specific.parameters, LdPruneParameters)
        assert result.analysis_specific.parameters.r2_threshold == 0.1
        assert result.analysis_specific.sample_sets == []

    def test_translate_nests_native_records_and_round_trips_the_payload(
        self,
    ) -> None:
        raw = self._minimal_raw()
        raw["analysis_specific"]["sample_sets"] = [_LD_PRUNE_SAMPLE_SET]
        result = LdPruneMetadataTranslator().translate(raw)

        (sample_set,) = result.analysis_specific.sample_sets
        assert isinstance(sample_set, _ext.LdPruneSampleSetSummary)
        chrom_name, chrom_stats = sample_set.per_chromosome[0]
        assert chrom_name == "chr21"
        assert type(chrom_stats) is _ext.LdPruneChromosomeStats
        assert chrom_stats.kept == 60
        assert sample_set.variant_qc == {"min_maf": 0.05}

        # The nested payload round-trips through the canonical wire shape.
        assert sample_set.to_dict() == _LD_PRUNE_SAMPLE_SET
        assert result.to_dict()["analysis_specific"]["sample_sets"] == [
            _LD_PRUNE_SAMPLE_SET
        ]


class TestLdClumpMetadataTranslator:
    def _minimal_raw(self) -> dict[str, object]:
        return _ld_envelope(
            "ld-clump",
            "clump-run-1",
            {
                "inputs": {
                    "genetic_data_path": "/data/gen",
                    "output_dir": "/out/clump",
                    "pvalue_source": "gwas:/out/gwas",
                },
                "parameters": {
                    "clump_p1": 5e-8,
                    "clump_p2": 0.01,
                    "clump_r2": 0.1,
                    "clump_kb": 250,
                    "clump_mode": "plink",
                    "output_layout": "hive",
                    "r2_bound_skip": "exact",
                },
                "units": [],
            },
        )

    def test_translate_produces_ld_clump_run_metadata(self) -> None:
        result = LdClumpMetadataTranslator().translate(self._minimal_raw())
        assert isinstance(result, LdClumpRunMetadata)
        assert result.run_id == "clump-run-1"
        assert isinstance(result.analysis_specific.inputs, LdClumpInputs)
        assert isinstance(result.analysis_specific.parameters, LdClumpParameters)
        assert result.analysis_specific.parameters.clump_kb == 250
        assert result.analysis_specific.units == []

    def test_translate_nests_native_units_and_round_trips_the_payload(
        self,
    ) -> None:
        raw = self._minimal_raw()
        raw["analysis_specific"]["units"] = [_LD_CLUMP_UNIT]
        result = LdClumpMetadataTranslator().translate(raw)

        (unit,) = result.analysis_specific.units
        assert isinstance(unit, _ext.LdClumpUnitSummary)
        assert unit.parquet_path == "EUR__phen1.clumps.parquet"

        # The nested payload round-trips through the canonical wire shape.
        assert unit.to_dict() == _LD_CLUMP_UNIT
        assert result.to_dict()["analysis_specific"]["units"] == [_LD_CLUMP_UNIT]


class TestGwasFilterMetadataTranslator:
    def test_missing_partitions_keep_phenotype_and_chrom_skips(self) -> None:
        raw = {
            "metadata_schema_version": 3,
            "parameter_resolution": [],
            "analysis_type": "gwas_filter",
            "run_id": "filter-run-1",
            "created_at": "2024-01-01T00:00:00Z",
            "output_root": "/out",
            "duration_seconds": 1.0,
            "tool_version": "0.1.0",
            "git_commit_hash": "abc",
            "machine_info": {
                "os": "linux",
                "arch": "x86_64",
                "num_cpus": 4,
                "cpu_info": "test",
                "blas_backend": "openblas",
            },
            "tags": [],
            "status": "ok",
            "analysis_specific": {
                "rows_kept": 4,
                "files_written": 2,
                "partitions_scanned": 2,
                "missing_partitions": 2,
                "missing": [
                    {
                        "sample_set_id": "mid",
                        "phenotype_id": "EM_239.21",
                        "chrom": "",
                        "path": "gs://bucket/gwas/sample_set_id=mid/phenotype_id=EM_239.21",
                    },
                    {
                        "sample_set_id": "eur",
                        "phenotype_id": "bmi",
                        "chrom": "9",
                        "path": "gs://bucket/gwas/sample_set_id=eur/phenotype_id=bmi/chrom=9",
                    },
                ],
            },
        }
        result = GwasFilterMetadataTranslator().translate(raw)
        assert isinstance(result, GwasFilterRunMetadata)
        payload = result.analysis_specific
        assert isinstance(payload, GwasFilterAnalysisMetadata)
        assert payload.partitions_scanned == 2
        assert payload.missing_partitions == 2
        phenotype, chrom = payload.missing
        assert isinstance(phenotype, GwasFilterMissingPartition)
        assert isinstance(chrom, GwasFilterMissingPartition)
        assert phenotype.chrom == ""
        assert phenotype.phenotype_id == "EM_239.21"
        assert chrom.chrom == "9"
        assert chrom.sample_set_id == "eur"


class TestVariantQcRecordTranslator:
    def _make_batch(self, *, with_lists: bool) -> pyarrow.RecordBatch:
        schema = ipc_bytes_to_schema(_ext.variant_qc_results_schema_ipc())
        row: dict[str, object] = {
            "sample_set_id": "EUR",
            "genetic_entity_id": "rs1",
            "chrom": "chr21",
            "n_het": 2,
            "n_hom_alt": 1,
            "n_hom_ref": 5,
            "n_missing": 0,
            "n_not_missing": 8,
            "ac": 4,
            "aaf": 0.25,
            "maf": 0.25,
            "mac": 4,
            "hwe_pvalue": None,
            "het_sample_ids": ["S0", "S1"] if with_lists else None,
            "hom_alt_sample_ids": ["S2"] if with_lists else None,
            "missing_sample_ids": None,
            "hom_ref_sample_ids": None,
        }
        table = pyarrow.Table.from_pylist([row], schema=schema)
        return table.to_batches()[0]

    def test_translate_batch_keeps_hive_columns_and_null_lists(self) -> None:
        schema = ipc_bytes_to_schema(_ext.variant_qc_results_schema_ipc())
        translator = VariantQcRecordTranslator(schema)
        record = next(translator.translate_batch(self._make_batch(with_lists=False)))
        assert isinstance(record, VariantQcResultRecord)
        assert record.sample_set_id == "EUR"
        assert record.chrom == "chr21"
        assert record.genetic_entity_id == "rs1"
        assert record.het_sample_ids is None
        assert record.hom_alt_sample_ids is None
        assert record.missing_sample_ids is None
        assert record.hom_ref_sample_ids is None
        assert record.hwe_pvalue is None

    def test_translate_batch_keeps_requested_sample_id_lists(self) -> None:
        schema = ipc_bytes_to_schema(_ext.variant_qc_results_schema_ipc())
        translator = VariantQcRecordTranslator(schema)
        record = next(translator.translate_batch(self._make_batch(with_lists=True)))
        assert record.het_sample_ids == ["S0", "S1"]
        assert record.hom_alt_sample_ids == ["S2"]
        assert record.missing_sample_ids is None


class TestWgrRecordTranslator:
    def _make_batch(self) -> pyarrow.RecordBatch:
        schema = ipc_bytes_to_schema(_ext.wgr_schema_ipc())
        row = {
            "sample_set_id": "EUR",
            "sample_id": "s1",
            "phenotype_id": "phen1",
            "chrom": "chr1",
            "loco_offset": 0.5,
            "trait_type": "binary",
        }
        table = pyarrow.Table.from_pylist([row], schema=schema)
        return table.to_batches()[0]

    def test_translate_batch_produces_correct_record(self) -> None:
        schema = ipc_bytes_to_schema(_ext.wgr_schema_ipc())
        translator = WgrRecordTranslator(schema)
        batch = self._make_batch()
        records = list(translator.translate_batch(batch))
        assert len(records) == 1
        record = records[0]
        assert isinstance(record, WgrResultRecord)
        assert record.sample_id == "s1"
        assert record.loco_offset == pytest.approx(0.5)
        assert record.trait_type == "binary"

    def test_a_batch_without_trait_type_translates_to_none(self) -> None:
        """A projection that leaves out the column, rather than the reader's
        null-filled column for pre-change files (`test_wgr_results_reader.py`)."""
        schema = ipc_bytes_to_schema(_ext.wgr_schema_ipc())
        batch = self._make_batch().drop_columns(["trait_type"])
        records = list(WgrRecordTranslator(schema).translate_batch(batch))
        assert records[0].trait_type is None
        assert records[0].loco_offset == pytest.approx(0.5)

    def test_to_dict_round_trips_batch_pylist(self) -> None:
        schema = ipc_bytes_to_schema(_ext.wgr_schema_ipc())
        translator = WgrRecordTranslator(schema)
        batch = self._make_batch()
        records = list(translator.translate_batch(batch))
        native = batch.to_pylist()
        for record, native_row in zip(records, native):
            assert record.to_dict() == native_row


# Every public metadata translator funnels its document through the shared v3
# envelope validator (`_translate_v3_envelope` -> `_require_v3_envelope`), and
# each one calls it separately, so a translator could silently stop calling it.
# The canonical rejection matrix lives on `TestGwasMetadataTranslator`; this
# parametrized wiring test owns "every translator still requires a v3
# envelope", including the two classes (`VariantQc`,
# `GwasConditional`) with no per-class rejection test of their own.
_METADATA_TRANSLATORS = [
    (GwasMetadataTranslator, "GWAS"),
    (MetaMetadataTranslator, "meta-analysis"),
    (WgrMetadataTranslator, "WGR"),
    (PhenoAssocMetadataTranslator, "pheno-assoc"),
    (PairwiseMrMetadataTranslator, "pairwise-MR"),
    (LdReportMetadataTranslator, "LD"),
    (LdPruneMetadataTranslator, "LD prune"),
    (LdClumpMetadataTranslator, "LD clump"),
    (PcaMetadataTranslator, "PCA"),
    (PcaProjectMetadataTranslator, "PCA project"),
    (GrmMetadataTranslator, "GRM"),
    (VariantQcMetadataTranslator, "variant QC"),
    (GwasConditionalMetadataTranslator, "gwas-conditional"),
]


@pytest.mark.parametrize(
    ("translator_cls", "label"),
    _METADATA_TRANSLATORS,
    ids=[cls.__name__ for cls, _ in _METADATA_TRANSLATORS],
)
@pytest.mark.parametrize(
    ("document", "version_label"),
    [
        pytest.param(
            {"run_id": "wiring-run", "analysis_type": "x"},
            "missing",
            id="v1-flat-no-version",
        ),
        pytest.param(
            {
                "run_id": "wiring-run",
                "analysis_specific": {"parameters": {}},
                "parameter_resolution": [],
                "metadata_schema_version": 1,
            },
            "1",
            id="v1-with-analysis-specific",
        ),
    ],
)
def test_every_metadata_translator_requires_a_v3_envelope(
    translator_cls: type, label: str, document: dict[str, object], version_label: str
) -> None:
    """Each metadata translator rejects a pre-v3 document through its own call.

    The flat v1 shape and the version-1 document with ``analysis_specific``
    both fail the shared validator; the second also drives the pheno-assoc
    compatibility shim before validation, so a translator that dropped its
    `_translate_v3_envelope` call — or a shim that swallowed the version —
    fails here even though the canonical matrix never exercises that class.
    """
    translator = translator_cls()
    with pytest.raises(
        ValueError,
        match=rf"^{re.escape(label)} run metadata for run_id 'wiring-run'",
    ) as excinfo:
        translator.translate(document)
    message = str(excinfo.value)
    assert "v3" in message
    assert version_label in message

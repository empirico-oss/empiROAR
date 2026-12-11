"""Tests for empiroar.testkit.core.readers registry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from empiroar.results import LdClumpResults, PhenoAssocResults, RoarDataset
from empiroar.testkit.core.readers import (
    DEFAULT_READERS,
    get_reader,
    known_output_types,
    read_roar_summary,
)


def test_reader_registry_contains_expected_types() -> None:
    assert set(DEFAULT_READERS) == {
        "gwas_results",
        "loco_offsets",
        "meta_results",
        "roar_dataset",
        "pheno_assoc_results",
        "ld_pairs",
        "ld_clump",
        "mr_results",
        "mr_instruments",
    }
    # ``from_path`` is a classmethod, so each attribute access is a fresh bound
    # method. Compare the underlying function, which is what the registry stores.
    assert DEFAULT_READERS["ld_clump"].__func__ is LdClumpResults.from_path.__func__
    assert set(known_output_types(DEFAULT_READERS)) == set(DEFAULT_READERS)
    for factory in DEFAULT_READERS.values():
        assert callable(factory)


def test_pheno_assoc_reader_reads_typed_run_metadata(tmp_path: Path) -> None:
    """The registry now yields a metadata-bearing PhenoAssocResults.

    pheno-assoc writes a ``pheno_assoc_run__{run_id}.jsonl`` sidecar under
    ``metadata/``; the reader parses it into typed ``PhenoAssocRunMetadata`` so
    perf-vs-baseline can read duration/resource metrics.
    """
    output_dir = tmp_path / "pwas"
    metadata_dir = output_dir / "metadata"
    metadata_dir.mkdir(parents=True)
    envelope = {
        "metadata_schema_version": 3,
        "parameter_resolution": [],
        "analysis_type": "pheno_assoc",
        "run_id": "run-xyz",
        "created_at": "2026-07-23T00:00:00Z",
        "output_root": str(output_dir),
        "duration_seconds": 4.25,
        "tool_version": "0.0.0",
        "git_commit_hash": "deadbeef",
        "machine_info": {
            "os": "linux",
            "arch": "aarch64",
            "num_cpus": 8,
            "cpu_info": "test",
            "blas_backend": "Accelerate",
        },
        "resource_profile": {
            "mem_resident_min_gib": 1.0,
            "mem_resident_max_gib": 3.5,
            "mem_resident_mean_gib": 2.0,
            "cpu_min_pct": 10.0,
            "cpu_max_pct": 700.0,
            "cpu_mean_pct": 350.0,
        },
        "tags": ["ci"],
        "analysis_specific": {
            "inputs": {
                "predictor_data_path": "p/",
                "response_data_path": "r/",
                "output_path": str(output_dir),
            },
            "parameters": {
                "num_threads": 8,
                "block_size": 512,
                "min_samples": 3,
                "normalize": True,
                "logistic_ols_fallback": True,
                "write_mode": "error-if-exists",
                "sample_id_column": "person_id",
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
                    "output_partition_root": f"{output_dir}/sample_set_id=all_samples",
                    "pair_model_counts": {"linear": 3, "logistic": 3},
                }
            ],
            "timing": {
                "total_seconds": 4.25,
                "load_seconds": 1.0,
                "fit_seconds": 3.0,
                "write_seconds": 0.25,
            },
            "exception_summary": {
                "n_rows_with_exceptions": 0,
                "work_units_with_failures": 0,
            },
        },
    }
    (metadata_dir / "pheno_assoc_run__run-xyz.jsonl").write_text(
        json.dumps(envelope) + "\n", encoding="utf-8"
    )

    reader = get_reader("pheno_assoc_results", str(output_dir), DEFAULT_READERS)
    assert isinstance(reader, PhenoAssocResults)

    records = list(reader.metadata.to_records())
    assert len(records) == 1
    meta = records[0]
    assert meta.run_id == "run-xyz"
    assert meta.duration_seconds == 4.25
    assert meta.resource_profile is not None
    assert meta.resource_profile.mem_resident_max_gib == 3.5
    assert meta.analysis_specific.total_results_count == 6
    assert meta.analysis_specific.sample_sets[0].pair_model_counts.linear == 3


def test_get_reader_unknown_type_raises() -> None:
    with pytest.raises(ValueError, match="unknown output type 'missing'"):
        get_reader("missing", "/tmp/out", DEFAULT_READERS)


def test_roar_dataset_reader_constructed_from_registry(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    metadata = {
        "total_sample_count": 1,
        "total_entity_count": 1,
        "sample_ids": ["s1"],
        "description": "registry",
        "file_mappings": [],
    }
    (dataset_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    dataset = get_reader("roar_dataset", str(dataset_dir), DEFAULT_READERS)
    assert isinstance(dataset, RoarDataset)
    summary = dataset.summary
    assert summary is not None
    assert summary.description == "registry"


def test_read_roar_summary_returns_the_dataset_summary(tmp_path: Path) -> None:
    (tmp_path / "metadata.json").write_text(
        json.dumps({"total_sample_count": 2, "sample_ids": ["a", "b"]}),
        encoding="utf-8",
    )
    reader = get_reader("roar_dataset", str(tmp_path), DEFAULT_READERS)

    summary = read_roar_summary(reader)

    assert summary is not None
    assert summary.sample_ids == ["a", "b"]


def test_read_roar_summary_is_none_without_metadata_json(tmp_path: Path) -> None:
    reader = get_reader("roar_dataset", str(tmp_path), DEFAULT_READERS)

    assert read_roar_summary(reader) is None


def test_read_roar_summary_rejects_a_reader_without_a_summary(tmp_path: Path) -> None:
    reader = get_reader("ld_clump", str(tmp_path), DEFAULT_READERS)

    with pytest.raises(TypeError, match="LdClumpResults"):
        read_roar_summary(reader)


def test_read_roar_summary_is_exported_from_the_package_root() -> None:
    import empiroar.testkit

    assert empiroar.testkit.read_roar_summary is read_roar_summary
    assert "read_roar_summary" in empiroar.testkit.__all__

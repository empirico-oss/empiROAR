#!/usr/bin/env python3
"""One-off helper to (re)generate records/metadata.py from OpenAPI JSON schemas."""

from pathlib import Path

OUTPUT = (
    Path(__file__).resolve().parents[1] / "python/empiroar/results/records/metadata.py"
)

HEADER = '''"""Typed GWAS and WGR run metadata dataclasses (hand-written from OpenAPI specs)."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, get_args, get_origin


def _to_dict(obj: object) -> object:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, list):
        return [_to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    return obj


def _coerce(value: object, annotation: object) -> object:
    if value is None:
        return None
    origin = get_origin(annotation)
    if origin is list:
        (item_type,) = get_args(annotation)
        if not isinstance(value, list):
            return value
        return [_coerce(v, item_type) for v in value]
    if origin is dict:
        return value
    args = get_args(annotation)
    if args and type(None) in args:
        non_none = [a for a in args if a is not type(None)][0]
        return _coerce(value, non_none)
    if is_dataclass(annotation) and isinstance(value, Mapping):
        return from_dict(annotation, value)
    return value


def from_dict(cls: type, raw: Mapping[str, object]) -> object:
    kwargs: dict[str, object] = {}
    for f in fields(cls):
        if f.name not in raw:
            kwargs[f.name] = None
            continue
        kwargs[f.name] = _coerce(raw[f.name], f.type)
    return cls(**kwargs)


'''

BODY = r"""
@dataclass(frozen=True, slots=True)
class MachineInfo:
    os: str
    arch: str
    num_cpus: int
    cpu_info: str
    blas_backend: str
    total_ram_gb: float | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class InputSampleCounts:
    genotype: int
    covariate: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenotypeSampleCounts:
    phenotype_id: str
    non_null_count: int
    n_cases: int | None = None
    n_controls: int | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GlobalSampleIntersection:
    before_intersection: InputSampleCounts
    per_phenotype: list[PhenotypeSampleCounts]
    intersected_count: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class ResourceProfileSummary:
    mem_resident_min_gib: float
    mem_resident_max_gib: float
    mem_resident_mean_gib: float
    cpu_min_pct: float
    cpu_max_pct: float
    cpu_mean_pct: float

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GwasInputs:
    genetic_data_path: str
    phenotype_data_path: str
    output_path: str
    covariate_data_path: str | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GwasParameters:
    num_threads: int
    block_size: int
    min_cell_count_threshold: int
    firth_threshold: float
    write_mode: str
    chromosomes: list[str]
    consistent_test_type_across_sample_sets: bool
    consistent_test_type_mcc_threshold: int
    consistent_test_type_mac_threshold: int
    consistent_test_type_p_threshold: float
    trait_type: str | None = None
    partition_columns: list[str] | None = None
    covariate_list: list[str] | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class RegressionStatistics:
    n_score_tests: int
    n_firth_regressions: int
    n_fisher_exact: int
    n_linear_regressions: int
    processing_time_seconds: float

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class SampleSetMetadata:
    sample_set_id: str
    sample_count: int
    intersected_sample_count: int
    phenotype_sample_counts: list[PhenotypeSampleCounts]
    results_count: int
    results_file_count: int
    output_partition_root: str
    loco_used: bool
    file_sample_count: int | None = None
    sample_set_source_path: str | None = None
    loco_root_resolved_path: str | None = None
    regression_stats: RegressionStatistics | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class LocoCoverageNumerics:
    n_cohort_eligible: int
    n_loco_missing: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class TripletException:
    sample_set_id: str
    phenotype_id: str
    chromosome: str
    category: str
    count: int
    loco_coverage: LocoCoverageNumerics | None = None
    example_detail: str | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class ExceptionTotals:
    total_with_errors: int
    triplets_planned: int
    triplets_with_results: int
    triplets_with_failures: int
    by_category: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class ExceptionSummary:
    totals: ExceptionTotals
    triplet_exceptions: list[TripletException] | None = None
    dropped_covariates: list[str] | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class VariantQcThresholdsMetadata:
    variant_list_present: bool
    min_mac: int | None = None
    max_mac: int | None = None
    min_maf: float | None = None
    max_maf: float | None = None
    max_missing: float | None = None
    variant_list_source: str | None = None
    variant_list_variant_count: int | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class VariantQcFilterStatsMetadata:
    total_input: int
    passed: int
    rejected_by_min_mac: int
    rejected_by_max_mac: int
    rejected_by_min_maf: int
    rejected_by_max_maf: int
    rejected_by_max_missing: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class SampleSetVariantQcMetadata:
    sample_set_id: str
    configured_thresholds: VariantQcThresholdsMetadata
    stats: VariantQcFilterStatsMetadata | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class VariantFilteringMetadata:
    variant_qc_active: bool
    variants_considered_count: int
    global_target_variants_present: bool
    global_target_variants_count: int | None = None
    sample_set_qc: list[SampleSetVariantQcMetadata] | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class GwasRunMetadata:
    run_id: str
    created_at: str
    duration_seconds: float
    tool_version: str
    git_commit_hash: str
    machine_info: MachineInfo
    global_sample_intersection: GlobalSampleIntersection
    inputs: GwasInputs
    parameters: GwasParameters
    total_results_count: int
    variants_processed_count: int
    phenotype_ids_processed: list[str]
    sample_set_ids: list[str]
    results_file_count: int
    sample_sets: list[SampleSetMetadata]
    tags: list[str]
    resource_profile: ResourceProfileSummary | None = None
    exception_summary: ExceptionSummary | None = None
    variant_filtering: VariantFilteringMetadata | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class WgrInputs:
    output_path: str
    genotype_file_path: str | None = None
    phenotype_file_path: str | None = None
    covariate_file_path: str | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class WgrParameters:
    cv_folds: int
    variants_per_block: int
    num_threads: int
    n_covariates: int
    write_mode: str
    covariate_list: list[str] | None = None
    gram_strategy: str | None = None
    emit_fold_assignments: bool | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class L1ConvergenceMetadata:
    n_non_converged_cells: int
    n_step_halving_exhausted_cells: int
    total_irls_iters: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class PhenotypeDimensions:
    n_valid_samples: int
    n_missing_samples: int
    projection_xt_shape: list[int]

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class WgrVariantQcThresholdsMetadata:
    variant_list_present: bool
    min_mac: int | None = None
    max_mac: int | None = None
    min_maf: float | None = None
    max_maf: float | None = None
    max_missing: float | None = None
    variant_list_source: str | None = None
    variant_list_variant_count: int | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class WgrVariantQcFilterStatsMetadata:
    total_input: int
    passed: int
    rejected_by_min_mac: int
    rejected_by_max_mac: int
    rejected_by_min_maf: int
    rejected_by_max_maf: int
    rejected_by_max_missing: int
    rejected_by_allowlist: int | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class WgrVariantQcMetadata:
    configured_thresholds: WgrVariantQcThresholdsMetadata
    stats: WgrVariantQcFilterStatsMetadata | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class WgrPhenotypeResult:
    phenotype_id: str
    status: str
    n_non_null_samples: int
    offsets_rel_paths: dict[str, str]
    n_cases: int | None = None
    n_controls: int | None = None
    level0_cache_rel_paths: dict[str, str] | None = None
    cpu_time_level_0_seconds: float | None = None
    cpu_time_gram_matrix_seconds: float | None = None
    cpu_time_preprocess_seconds: float | None = None
    duration_level_1_seconds: float | None = None
    error_message: str | None = None
    error_stage: str | None = None
    missingness_rate: float | None = None
    valid_per_fold: list[int] | None = None
    missing_per_fold: list[int] | None = None
    dimensions: PhenotypeDimensions | None = None
    convergence: L1ConvergenceMetadata | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class WgrSampleSetMetadata:
    sample_set_id: str
    sample_count: int
    intersected_sample_count: int
    phenotype_sample_counts: list[PhenotypeSampleCounts]
    phenotype_results: list[WgrPhenotypeResult]
    output_partition_root: str
    sample_set_source_path: str | None = None
    fold_assignments_rel_path: str | None = None
    variant_qc: WgrVariantQcMetadata | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class Level0Dimensions:
    n_union_samples: int
    n_covariates: int
    n_folds: int
    n_lambdas: int
    n_blocks: int
    variants_per_block: int
    n_level0_features: int
    gram_matrix_shape: list[int]
    genotype_block_shape: list[int]
    projection_xt_shape: list[int]
    genotype_block_bytes: int
    gram_matrix_bytes: int

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class WgrFailedPhenotype:
    phenotype_id: str
    stage: str
    error_message: str

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class WgrExceptionSummary:
    failure_counts: dict[str, int]
    total_failed_phenotypes: int
    failed_phenotypes: list[WgrFailedPhenotype] | None = None
    partial_convergence_phenotypes: list[str] | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)


@dataclass(frozen=True, slots=True)
class WgrRunMetadata:
    run_id: str
    created_at: str
    duration_seconds: float
    tool_version: str
    git_commit_hash: str
    machine_info: MachineInfo
    global_sample_intersection: GlobalSampleIntersection
    inputs: WgrInputs
    parameters: WgrParameters
    phenotype_ids_processed: list[str]
    sample_set_ids: list[str]
    sample_sets: list[WgrSampleSetMetadata]
    tags: list[str]
    resource_profile: ResourceProfileSummary | None = None
    dropped_covariates: list[str] | None = None
    data_loading_seconds: float | None = None
    duration_level_0_seconds: float | None = None
    duration_level_1_seconds: float | None = None
    level0_block_duration_seconds_min: float | None = None
    level0_block_duration_seconds_max: float | None = None
    level0_block_duration_seconds_avg: float | None = None
    shared_preprocess_time_seconds: float | None = None
    shared_gram_time_seconds: float | None = None
    level0_dimensions: Level0Dimensions | None = None
    exception_summary: WgrExceptionSummary | None = None

    def to_dict(self) -> dict[str, object]:
        return _to_dict(self)
"""

if __name__ == "__main__":
    OUTPUT.write_text(HEADER + BODY)
    print(f"wrote {OUTPUT}")

import json
import sys
from pathlib import Path

import pandas as pd  # optional, kept since it was in the original script


"""
Convert GWAS run metadata JSONL files from a directory to a Parquet table.

Supports both GCS (gs://) and local file system paths.
Each JSONL file may contain one or more JSON records (one per line).
The script flattens nested structures and aggregates sample_sets data.
"""

# C4 instance pricing (us-central1, on-demand) as of January 2026
# Source: https://cloud.google.com/compute/all-pricing
C4_PRICING: dict[str, dict] = {
    # c4-highcpu: ~2 GiB/vCPU
    "c4-highcpu-2": {"vcpus": 2, "memory_gib": 4, "hourly_rate": 0.085052},
    "c4-highcpu-4": {"vcpus": 4, "memory_gib": 8, "hourly_rate": 0.170104},
    "c4-highcpu-8": {"vcpus": 8, "memory_gib": 16, "hourly_rate": 0.340208},
    "c4-highcpu-16": {"vcpus": 16, "memory_gib": 32, "hourly_rate": 0.680416},
    "c4-highcpu-24": {"vcpus": 24, "memory_gib": 48, "hourly_rate": 1.020624},
    "c4-highcpu-32": {"vcpus": 32, "memory_gib": 64, "hourly_rate": 1.360832},
    "c4-highcpu-48": {"vcpus": 48, "memory_gib": 96, "hourly_rate": 2.041248},
    "c4-highcpu-96": {"vcpus": 96, "memory_gib": 192, "hourly_rate": 4.082496},
    "c4-highcpu-144": {"vcpus": 144, "memory_gib": 288, "hourly_rate": 6.123744},
    "c4-highcpu-192": {"vcpus": 192, "memory_gib": 384, "hourly_rate": 8.164992},
    "c4-highcpu-288": {"vcpus": 288, "memory_gib": 576, "hourly_rate": 12.247488},
    # c4-standard: ~3.75 GiB/vCPU
    "c4-standard-2": {"vcpus": 2, "memory_gib": 7, "hourly_rate": 0.096866},
    "c4-standard-4": {"vcpus": 4, "memory_gib": 15, "hourly_rate": 0.19767},
    "c4-standard-8": {"vcpus": 8, "memory_gib": 30, "hourly_rate": 0.39534},
    "c4-standard-16": {"vcpus": 16, "memory_gib": 60, "hourly_rate": 0.79068},
    "c4-standard-24": {"vcpus": 24, "memory_gib": 90, "hourly_rate": 1.18602},
    "c4-standard-32": {"vcpus": 32, "memory_gib": 120, "hourly_rate": 1.58136},
    "c4-standard-48": {"vcpus": 48, "memory_gib": 180, "hourly_rate": 2.37204},
    "c4-standard-96": {"vcpus": 96, "memory_gib": 360, "hourly_rate": 4.74408},
    "c4-standard-144": {"vcpus": 144, "memory_gib": 540, "hourly_rate": 7.11612},
    "c4-standard-192": {"vcpus": 192, "memory_gib": 720, "hourly_rate": 9.48816},
    "c4-standard-288": {"vcpus": 288, "memory_gib": 1080, "hourly_rate": 14.23224},
    # c4-highmem: ~7.75 GiB/vCPU
    "c4-highmem-2": {"vcpus": 2, "memory_gib": 15, "hourly_rate": 0.12837},
    "c4-highmem-4": {"vcpus": 4, "memory_gib": 31, "hourly_rate": 0.260678},
    "c4-highmem-8": {"vcpus": 8, "memory_gib": 62, "hourly_rate": 0.521356},
    "c4-highmem-16": {"vcpus": 16, "memory_gib": 124, "hourly_rate": 1.042712},
    "c4-highmem-24": {"vcpus": 24, "memory_gib": 186, "hourly_rate": 1.564068},
    "c4-highmem-32": {"vcpus": 32, "memory_gib": 248, "hourly_rate": 2.085424},
    "c4-highmem-48": {"vcpus": 48, "memory_gib": 372, "hourly_rate": 3.128136},
    "c4-highmem-96": {"vcpus": 96, "memory_gib": 744, "hourly_rate": 6.256272},
    "c4-highmem-144": {"vcpus": 144, "memory_gib": 1116, "hourly_rate": 9.384408},
    "c4-highmem-192": {"vcpus": 192, "memory_gib": 1488, "hourly_rate": 12.512544},
    "c4-highmem-288": {"vcpus": 288, "memory_gib": 2232, "hourly_rate": 18.768816},
}

C4_VCPU_SIZES = [2, 4, 8, 16, 24, 32, 48, 96, 144, 192, 288]


def predict_instance_type_and_cost(
    num_cpus: int | None,
    total_ram_gb: float | None,
    duration_seconds: float | None,
) -> tuple[str | None, float | None]:
    """
    Predict the GCP C4 instance type based on CPU count and memory,
    then calculate the estimated cost from duration and hourly rate.

    Returns:
        (instance_type, estimated_cost_usd) or (None, None) if prediction not possible.
    """
    if num_cpus is None or total_ram_gb is None or num_cpus <= 0:
        return None, None

    # Calculate memory-to-vCPU ratio to determine variant
    memory_ratio = total_ram_gb / num_cpus

    # Classify variant based on ratio thresholds
    if memory_ratio <= 2.5:
        variant = "highcpu"
    elif memory_ratio <= 5.5:
        variant = "standard"
    else:
        variant = "highmem"

    # Find the nearest valid C4 vCPU size (round up to ensure capacity)
    matched_vcpus = C4_VCPU_SIZES[-1]  # Default to largest
    for size in C4_VCPU_SIZES:
        if size >= num_cpus:
            matched_vcpus = size
            break

    instance_type = f"c4-{variant}-{matched_vcpus}"

    # Get pricing info
    pricing_info = C4_PRICING.get(instance_type)
    if pricing_info is None:
        return instance_type, None

    hourly_rate = pricing_info["hourly_rate"]

    # Calculate cost if duration is available
    if duration_seconds is not None and duration_seconds > 0:
        hours = duration_seconds / 3600.0
        estimated_cost = hourly_rate * hours
    else:
        estimated_cost = None

    return instance_type, estimated_cost


def flatten_record(record: dict) -> dict:
    """Flatten a single GWAS run record into a tabular row."""
    row = {}

    # Top-level fields
    for key in [
        "run_id",
        "created_at",
        "duration_seconds",
        "tool_version",
        "total_results_count",
        "variants_processed_count",
        "results_file_count",
    ]:
        row[key] = record.get(key)

    # Array fields
    row["tags"] = record.get("tags", [])
    row["phenotype_ids_processed"] = record.get("phenotype_ids_processed", [])
    row["sample_set_ids"] = record.get("sample_set_ids", [])

    # machine_info
    machine_info = record.get("machine_info", {})
    for key in ["os", "arch", "num_cpus", "cpu_info", "blas_backend", "total_ram_gb"]:
        row[f"machine_info_{key}"] = machine_info.get(key)

    # inputs
    inputs = record.get("inputs", {})
    for key in [
        "genetic_data_path",
        "phenotype_data_path",
        "covariate_data_path",
        "output_path",
    ]:
        row[f"inputs_{key}"] = inputs.get(key)

    # parameters (scalar)
    params = record.get("parameters", {})
    for key in [
        "num_threads",
        "block_size",
        "min_cell_count_threshold",
        "firth_threshold",
        "trait_type",
        "write_mode",
        "consistent_test_type_across_sample_sets",
        "consistent_test_type_mcc_threshold",
        "consistent_test_type_mac_threshold",
        "consistent_test_type_p_threshold",
    ]:
        row[f"parameters_{key}"] = params.get(key)

    # parameters (arrays)
    row["parameters_partition_columns"] = params.get("partition_columns", [])
    row["parameters_covariate_list"] = params.get("covariate_list", [])
    row["parameters_chromosomes"] = params.get("chromosomes", [])

    # resource_profile
    resource = record.get("resource_profile", {})
    for key in [
        "mem_resident_min_gib",
        "mem_resident_max_gib",
        "mem_resident_mean_gib",
        "cpu_min_pct",
        "cpu_max_pct",
        "cpu_mean_pct",
    ]:
        row[f"resource_profile_{key}"] = resource.get(key)

    # Aggregate sample_sets
    sample_sets = record.get("sample_sets", [])
    row["num_sample_sets"] = len(sample_sets)
    row["total_sample_count"] = sum(ss.get("sample_count", 0) for ss in sample_sets)
    row["sample_sets_summary"] = [
        f"{ss.get('sample_set_id')}:{ss.get('sample_count', 0)}" for ss in sample_sets
    ]

    # Estimate GCP instance type and cost
    instance_type, estimated_cost = predict_instance_type_and_cost(
        num_cpus=machine_info.get("num_cpus"),
        total_ram_gb=machine_info.get("total_ram_gb"),
        duration_seconds=record.get("duration_seconds"),
    )
    row["estimated_instance_type"] = instance_type
    row["estimated_cost_usd"] = estimated_cost

    # Extrapolate cost to 10k phenotypes across 22 chromosomes
    num_phenotypes = len(record.get("phenotype_ids_processed", []))
    if estimated_cost is not None and num_phenotypes > 0:
        row["estimated_total_cost_10k_phes"] = (
            estimated_cost * (10000 / num_phenotypes) * 22
        )
    else:
        row["estimated_total_cost_10k_phes"] = None

    return row


def is_gcs_path(path: str) -> bool:
    return path.startswith("gs://")


def list_jsonl_files_local(directory: str) -> list[str]:
    path = Path(directory)
    if not path.exists():
        raise FileNotFoundError(f"Local path not found: {directory}")
    return [str(f) for f in path.glob("*.jsonl")]


def list_jsonl_files_gcs(gcs_path: str, fs) -> list[str]:
    gcs_path = gcs_path[5:].rstrip("/") if gcs_path.startswith("gs://") else gcs_path
    files = []
    for item in fs.ls(gcs_path, detail=True):
        path = item["name"] if isinstance(item, dict) else item
        if path.endswith(".jsonl"):
            files.append(path)
    return files


def read_jsonl_local(file_path: str) -> list[dict]:
    records = []
    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"Skipping invalid JSON in {file_path}: {e}")
    return records


def read_jsonl_gcs(gcs_path: str, fs) -> list[dict]:
    records = []
    with fs.open(gcs_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"Skipping invalid JSON in {gcs_path}: {e}")
    return records


def convert_gwas_jsonl_to_parquet(
    input_directory: str,
    output_path: str,
    verbose: bool = False,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    use_gcs = is_gcs_path(input_directory)
    fs = None

    if use_gcs:
        import gcsfs

        fs = gcsfs.GCSFileSystem()

    jsonl_files = (
        list_jsonl_files_gcs(input_directory, fs)
        if use_gcs
        else list_jsonl_files_local(input_directory)
    )

    rows = []
    for jsonl_file in jsonl_files:
        if verbose:
            print(f"Reading {jsonl_file}")
        records = (
            read_jsonl_gcs(jsonl_file, fs) if use_gcs else read_jsonl_local(jsonl_file)
        )
        for record in records:
            rows.append(flatten_record(record))

    if not rows:
        raise ValueError("No valid records found")

    schema = pa.schema(
        [
            pa.field("run_id", pa.string()),
            pa.field("created_at", pa.string()),
            pa.field("duration_seconds", pa.float64()),
            pa.field("estimated_instance_type", pa.string()),
            pa.field("estimated_cost_usd", pa.float64()),
            pa.field("estimated_total_cost_10k_phes", pa.float64()),
            pa.field("parameters_block_size", pa.int64()),
            pa.field("resource_profile_mem_resident_max_gib", pa.float64()),
            pa.field("machine_info_total_ram_gb", pa.float64()),
            pa.field("resource_profile_cpu_max_pct", pa.float64()),
            pa.field("parameters_consistent_test_type_p_threshold", pa.float64()),
            pa.field("tool_version", pa.string()),
            pa.field("total_results_count", pa.int64()),
            pa.field("variants_processed_count", pa.int64()),
            pa.field("results_file_count", pa.int64()),
            pa.field("tags", pa.list_(pa.string())),
            pa.field("phenotype_ids_processed", pa.list_(pa.string())),
            pa.field("sample_set_ids", pa.list_(pa.string())),
            pa.field("machine_info_os", pa.string()),
            pa.field("machine_info_arch", pa.string()),
            pa.field("machine_info_num_cpus", pa.int64()),
            pa.field("machine_info_cpu_info", pa.string()),
            pa.field("machine_info_blas_backend", pa.string()),
            pa.field("inputs_genetic_data_path", pa.string()),
            pa.field("inputs_phenotype_data_path", pa.string()),
            pa.field("inputs_covariate_data_path", pa.string()),
            pa.field("inputs_output_path", pa.string()),
            pa.field("parameters_num_threads", pa.int64()),
            pa.field("parameters_min_cell_count_threshold", pa.int64()),
            pa.field("parameters_firth_threshold", pa.float64()),
            pa.field("parameters_trait_type", pa.string()),
            pa.field("parameters_write_mode", pa.string()),
            pa.field("parameters_consistent_test_type_across_sample_sets", pa.bool_()),
            pa.field("parameters_consistent_test_type_mcc_threshold", pa.int64()),
            pa.field("parameters_consistent_test_type_mac_threshold", pa.int64()),
            pa.field("parameters_partition_columns", pa.list_(pa.string())),
            pa.field("parameters_covariate_list", pa.list_(pa.string())),
            pa.field("parameters_chromosomes", pa.list_(pa.string())),
            pa.field("resource_profile_mem_resident_min_gib", pa.float64()),
            pa.field("resource_profile_mem_resident_mean_gib", pa.float64()),
            pa.field("resource_profile_cpu_min_pct", pa.float64()),
            pa.field("resource_profile_cpu_mean_pct", pa.float64()),
            pa.field("num_sample_sets", pa.int64()),
            pa.field("total_sample_count", pa.int64()),
            pa.field("sample_sets_summary", pa.list_(pa.string())),
        ]
    )

    arrays = {
        field.name: pa.array([row.get(field.name) for row in rows], type=field.type)
        for field in schema
    }

    table = pa.Table.from_pydict(arrays, schema=schema)
    pq.write_table(table, output_path, compression="snappy")

    print(f"Wrote {len(rows)} rows to {output_path}")

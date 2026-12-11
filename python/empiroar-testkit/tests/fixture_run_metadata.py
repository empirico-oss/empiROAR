"""Helper for fixture-backed fake tools that stand in for a real empiroar run."""

from __future__ import annotations

import json
from pathlib import Path

GWAS_RUN_PREFIX = "gwas_run__"

FAST_RUN = "fast-run"
SLOW_RUN = "slow-run"
FAST_DURATION = 1.7
SLOW_DURATION = 968.2


def metadata_payload(
    run_id: str,
    *,
    duration_seconds: float,
    machine_info: dict | None = None,
) -> dict:
    """A minimal but schema-complete GWAS run-metadata record."""
    payload = {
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
            "chromosomes": ["chr1"],
            "consistent_test_type_across_sample_sets": False,
            "consistent_test_type_mcc_threshold": 0,
            "consistent_test_type_mac_threshold": 0,
            "consistent_test_type_p_threshold": 0.05,
        },
        "total_results_count": 1,
        "variants_processed_count": 1,
        "phenotype_ids_processed": ["phen1"],
        "sample_set_ids": ["EUR"],
        "results_file_count": 1,
        "sample_sets": [],
    }
    return {
        "metadata_schema_version": 3,
        "parameter_resolution": [],
        "analysis_type": "gwas",
        "run_id": run_id,
        "created_at": "2024-01-01T00:00:00Z",
        "output_root": "/out",
        "duration_seconds": duration_seconds,
        "tool_version": "0.1.0",
        "git_commit_hash": "abc",
        "machine_info": machine_info
        or {
            "os": "linux",
            "arch": "x86_64",
            "num_cpus": 4,
            "cpu_info": "Intel(R) Xeon(R)",
            "blas_backend": "mkl",
            "total_ram_gb": 32.0,
        },
        "tags": [],
        "status": "ok",
        "resource_profile": {
            "mem_resident_min_gib": 0.5,
            "mem_resident_max_gib": 1.0,
            "mem_resident_mean_gib": 0.75,
            "cpu_min_pct": 1.0,
            "cpu_max_pct": 90.0,
            "cpu_mean_pct": 45.0,
        },
        "analysis_specific": payload,
    }


# Two runs on *different* machines. Machine info is usually invariant across
# runs sharing a directory, so only a divergent pair exercises the paths that
# derive an environment class without a run id.
DIVERGENT_MACHINES: dict[str, dict] = {
    FAST_RUN: {
        "os": "linux",
        "arch": "x86_64",
        "num_cpus": 4,
        "cpu_info": "Intel(R) Xeon(R)",
        "blas_backend": "mkl",
        "total_ram_gb": 32.0,
    },
    SLOW_RUN: {
        "os": "darwin",
        "arch": "aarch64",
        "num_cpus": 10,
        "cpu_info": "Apple M1 Pro",
        "blas_backend": "accelerate",
        "total_ram_gb": 64.0,
    },
}


def write_multi_run_sidecars(
    output_root: Path,
    *,
    divergent_machines: bool = False,
) -> None:
    """Replace an output's sidecars with two runs' records.

    Models the now-normal case: repeated runs write into one tree, and
    consolidating tiles collect sidecars from every merged run. A single-sidecar
    fixture cannot detect metadata misattribution at all.

    Args:
        output_root: Output directory whose ``metadata/`` is rewritten.
        divergent_machines: When true the two runs report different machines, so
            paths that derive an environment class from agreement across
            sidecars have no single answer either.
    """
    meta_dir = output_root / "metadata"
    for stale in meta_dir.glob("*.jsonl"):
        stale.unlink()
    for run_id, duration in ((FAST_RUN, FAST_DURATION), (SLOW_RUN, SLOW_DURATION)):
        machine_info = DIVERGENT_MACHINES[run_id] if divergent_machines else None
        payload = metadata_payload(
            run_id, duration_seconds=duration, machine_info=machine_info
        )
        (meta_dir / f"{GWAS_RUN_PREFIX}{run_id}.jsonl").write_text(
            json.dumps(payload) + "\n", encoding="utf-8"
        )


def collapse_to_single_sidecar(output_root: Path, *, run_id: str) -> str:
    """Rewrite a copied fixture's sidecars as one record keyed by ``run_id``.

    A real GWAS invocation writes exactly one sidecar, named after the run it
    just performed. The packaged iter1 fixture ships two, so copying it verbatim
    models a directory holding two unrelated runs and makes per-run metrics such
    as duration ambiguous. Collapsing to a single record under the caller's run
    id keeps fixture-backed tools faithful to the real one.

    Args:
        output_root: Output directory the fixture was copied into.
        run_id: Run id the fake tool reports; becomes the sidecar's name and id.

    Returns:
        ``run_id``, so callers can use this inline when building a ``RunRef``.
    """
    meta_dir = output_root / "metadata"
    sidecars = sorted(meta_dir.glob(f"{GWAS_RUN_PREFIX}*.jsonl"))
    if not sidecars:
        return run_id

    first = sidecars[0].read_text(encoding="utf-8").splitlines()
    payload = json.loads(next(line for line in first if line.strip()))
    payload["run_id"] = run_id
    for stale in sidecars:
        stale.unlink()
    (meta_dir / f"{GWAS_RUN_PREFIX}{run_id}.jsonl").write_text(
        json.dumps(payload) + "\n", encoding="utf-8"
    )
    return run_id

#!/usr/bin/env python3
"""Generate the iter-1 GWAS output directory used by unit tests."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import pyarrow
import pyarrow.parquet as pq

# This fixture is generated on demand into a caller-supplied directory (tests use a
# session-scoped pytest tmp dir) and is deliberately never cached inside the package:
# `write_iter1_gwas_fixture` writes with `existing_data_behavior="delete_matching"` and
# pyarrow names files by random UUID, so any checked-in copy is destroyed and replaced
# the first time it is regenerated.


def has_parquet_results(root: pathlib.Path) -> bool:
    """Return True when ``root`` contains at least one parquet result file."""
    return any(root.rglob("*.parquet"))


def ensure_parquet_results(root: pathlib.Path) -> None:
    """Write the fixture under ``root`` only when no parquet results exist yet."""
    if has_parquet_results(root):
        return
    write_iter1_gwas_fixture(root)


def write_iter1_gwas_fixture(
    root: pathlib.Path, *, schema: pyarrow.Schema | None = None
) -> pathlib.Path:
    """Write hive-partitioned GWAS parquet, metadata JSONL, and logs under ``root``.

    Args:
        root: Directory to write the output tree into.
        schema: Optional dataset schema to cast the rows to before writing. By
            default pyarrow infers the file types from the Python rows (``int64``
            counts, ``null`` for all-``None`` columns), which differ from the types
            the empiroar writer produces. Pass the logical results schema to get
            files with the production column types, as a reader with a strict
            schema (the lazy Polars scan) requires.

    Returns:
        ``root``.
    """
    root.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    phenotypes = ["phen1", "phen2", "phen3"]
    chroms = ["chr1", "chr2"]
    pos = 0
    for phen in phenotypes:
        for chrom in chroms:
            for _ in range(3):
                pos += 1
                rows.append(
                    _gwas_row(
                        variant_id=f"rs{pos}",
                        phenotype_id=phen,
                        chrom=chrom,
                        position=pos,
                        p_value=0.01 * pos,
                    )
                )
    table = pyarrow.Table.from_pylist(rows)
    if schema is not None:
        table = table.select(schema.names).cast(schema)
    float_columns = [
        field.name for field in table.schema if pyarrow.types.is_floating(field.type)
    ]
    # ``delete_matching`` clears prior partition contents so repeated writes are
    # idempotent. The PyArrow default (``overwrite_or_ignore``) leaves existing
    # files in place and adds fresh UUID-named ones, doubling row counts when the
    # fixture is regenerated on top of an existing tree.
    pq.write_to_dataset(
        table,
        root_path=str(root),
        partition_cols=["phenotype_id", "chrom", "sample_set_id"],
        existing_data_behavior="delete_matching",
        # Match crates/empiroar-parquet/src/options.rs production float encoding.
        column_encoding={column: "BYTE_STREAM_SPLIT" for column in float_columns},
        use_dictionary=False,
    )

    meta_dir = root / "metadata"
    meta_dir.mkdir(exist_ok=True)
    (meta_dir / "gwas_run__run001.jsonl").write_text(
        json.dumps(_minimal_gwas_metadata("run001")) + "\n"
    )
    (meta_dir / "gwas_run__run002.jsonl").write_text(
        json.dumps(_minimal_gwas_metadata("run002", extra_field=True)) + "\n"
    )

    logs_dir = root / "logs"
    logs_dir.mkdir(exist_ok=True)
    (logs_dir / "run001.log").write_text("Starting run\nrun complete\n")

    return root


def _minimal_gwas_metadata(run_id: str, *, extra_field: bool = False) -> dict:
    payload = {
        "global_sample_intersection": {
            "before_intersection": {"genotype": 100, "covariate": 100},
            "per_phenotype": [
                {"phenotype_id": "phen1", "non_null_count": 90},
            ],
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
        "sample_sets": [
            {
                "sample_set_id": "EUR",
                "sample_count": 100,
                "intersected_sample_count": 90,
                "phenotype_sample_counts": [
                    {"phenotype_id": "phen1", "non_null_count": 90}
                ],
                "results_count": 18,
                "results_file_count": 6,
                "output_partition_root": "results",
                "loco_used": False,
            }
        ],
        "effect_allele_orientation": "alt",
    }
    base = {
        "metadata_schema_version": 3,
        "parameter_resolution": [],
        "analysis_type": "gwas",
        "run_id": run_id,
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
        "analysis_specific": payload,
    }
    if extra_field:
        base["experiment_label"] = "pilot"
    return base


def _gwas_row(
    *,
    variant_id: str,
    phenotype_id: str,
    chrom: str,
    position: int,
    p_value: float,
) -> dict:
    return {
        "genetic_entity_id": variant_id,
        "phenotype_id": phenotype_id,
        "sample_set_id": "EUR",
        "chrom": chrom,
        "position": position,
        "effect_allele": None,
        "other_allele": None,
        "p_value": p_value,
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


def main() -> None:
    """Write the fixture to an explicit destination, for eyeballing it by hand.

    The destination is required: there is no in-repo default, so this cannot leave
    generated parquet behind in the source tree.
    """
    import shutil

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dest",
        type=pathlib.Path,
        help="Directory to write the fixture tree into (recreated if it exists).",
    )
    dest = parser.parse_args().dest
    if dest.exists():
        shutil.rmtree(dest)
    path = write_iter1_gwas_fixture(dest)
    print(f"Wrote fixture to {path}", file=sys.stderr)


if __name__ == "__main__":
    main()

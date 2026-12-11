#!/usr/bin/env python3
# /// script
# dependencies = [
#   "numpy",
#   "pandas",
#   "pyarrow",
# ]
# ///
"""
Generate modified phenotype/covariate parquet fixtures for REGENIE discrepancy testing.

Modes:
  --inject-phenotype-missing RATE  Null out RATE fraction of a phenotype column for a pop
  --inject-covariate-missing RATE  Drop RATE fraction of pop rows from covariate parquet
  --shuffle-sample-order           Rewrite parquet with randomized row order

All modes write output to --output-dir, leaving the source unchanged.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-phenotype-dir", help="Source phenotype parquet directory")
    parser.add_argument("--src-covariate-dir", help="Source covariate parquet directory")
    parser.add_argument("--pop-fam", required=True, help="FAM file defining the target population")
    parser.add_argument("--phenotype-id", help="Phenotype column to modify")
    parser.add_argument("--id-column", default="eid", help="Sample ID column name (default: eid)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--output-dir", required=True, help="Output directory for modified parquet")

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--inject-phenotype-missing",
        type=float,
        metavar="RATE",
        help="Fraction of valid phenotype values to null out (0.0-1.0)",
    )
    group.add_argument(
        "--inject-covariate-missing",
        type=float,
        metavar="RATE",
        help="Fraction of pop rows to drop from covariate parquet (0.0-1.0)",
    )
    group.add_argument(
        "--shuffle-sample-order",
        action="store_true",
        help="Rewrite phenotype parquet with randomized row order",
    )
    return parser.parse_args()


def read_fam_iids(fam_path: str) -> set[str]:
    iids: set[str] = set()
    with open(fam_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                iids.add(parts[1])
    return iids


def inject_phenotype_missing(
    src_dir: str,
    output_dir: str,
    pop_fam: str,
    phenotype_id: str,
    id_column: str,
    rate: float,
    seed: int,
) -> None:
    pop_iids = read_fam_iids(pop_fam)
    print(f"Pop samples from FAM: {len(pop_iids)}")

    dataset = ds.dataset(src_dir, format="parquet", partitioning="hive")
    table = dataset.to_table()
    print(f"Source table: {table.num_rows} rows, {len(table.column_names)} cols")

    col_idx = table.column_names.index(phenotype_id)
    df = table.to_pandas()

    ids_str = df[id_column].astype(str)
    pop_mask = ids_str.isin(pop_iids)
    valid_mask = pop_mask & df[phenotype_id].notna()
    valid_indices = np.where(valid_mask)[0]

    rng = np.random.default_rng(seed=seed)
    n_to_null = int(len(valid_indices) * rate)
    null_indices = rng.choice(valid_indices, size=n_to_null, replace=False)

    df.loc[null_indices, phenotype_id] = np.nan

    result = pa.Table.from_pandas(df, preserve_index=False)
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)
    pq.write_to_dataset(result, output_dir)

    remaining_valid = df.loc[pop_mask, phenotype_id].notna().sum()
    original_valid = len(valid_indices)
    print(f"Pop valid before: {original_valid}, after: {remaining_valid}")
    print(f"Nulled {n_to_null} values ({rate*100:.0f}%)")
    print(f"Output: {output_dir}")


def inject_covariate_missing(
    src_dir: str,
    output_dir: str,
    pop_fam: str,
    id_column: str,
    rate: float,
    seed: int,
) -> None:
    pop_iids = read_fam_iids(pop_fam)
    print(f"Pop samples from FAM: {len(pop_iids)}")

    dataset = ds.dataset(src_dir, format="parquet", partitioning="hive")
    table = dataset.to_table()
    print(f"Source table: {table.num_rows} rows")

    ids = [str(x) for x in table.column(id_column).to_pylist()]
    pop_indices = [i for i, sid in enumerate(ids) if sid in pop_iids]
    print(f"Pop rows in covariate table: {len(pop_indices)}")

    rng = np.random.default_rng(seed=seed)
    n_to_drop = int(len(pop_indices) * rate)
    drop_indices = set(rng.choice(pop_indices, size=n_to_drop, replace=False).tolist())
    print(f"Dropping {n_to_drop} pop rows ({rate*100:.0f}%)")

    keep_mask = [i not in drop_indices for i in range(table.num_rows)]
    filtered = table.filter(keep_mask)
    print(f"Filtered: {filtered.num_rows} rows (removed {table.num_rows - filtered.num_rows})")

    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)
    pq.write_to_dataset(filtered, output_dir)
    print(f"Output: {output_dir}")


def shuffle_sample_order(
    src_dir: str,
    output_dir: str,
    seed: int,
) -> None:
    dataset = ds.dataset(src_dir, format="parquet", partitioning="hive")
    table = dataset.to_table()
    print(f"Source table: {table.num_rows} rows")

    rng = np.random.default_rng(seed=seed)
    indices = rng.permutation(table.num_rows).tolist()
    shuffled = table.take(indices)
    print(f"Shuffled {table.num_rows} rows")

    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)
    pq.write_to_dataset(shuffled, output_dir)
    print(f"Output: {output_dir}")


def main() -> None:
    args = parse_args()

    if args.inject_phenotype_missing is not None:
        if not args.src_phenotype_dir:
            raise SystemExit("--src-phenotype-dir is required for --inject-phenotype-missing")
        if not args.phenotype_id:
            raise SystemExit("--phenotype-id is required for --inject-phenotype-missing")
        inject_phenotype_missing(
            args.src_phenotype_dir,
            args.output_dir,
            args.pop_fam,
            args.phenotype_id,
            args.id_column,
            args.inject_phenotype_missing,
            args.seed,
        )
    elif args.inject_covariate_missing is not None:
        if not args.src_covariate_dir:
            raise SystemExit("--src-covariate-dir is required for --inject-covariate-missing")
        inject_covariate_missing(
            args.src_covariate_dir,
            args.output_dir,
            args.pop_fam,
            args.id_column,
            args.inject_covariate_missing,
            args.seed,
        )
    elif args.shuffle_sample_order:
        src = args.src_phenotype_dir or args.src_covariate_dir
        if not src:
            raise SystemExit(
                "--src-phenotype-dir or --src-covariate-dir required for --shuffle-sample-order"
            )
        shuffle_sample_order(src, args.output_dir, args.seed)


if __name__ == "__main__":
    main()

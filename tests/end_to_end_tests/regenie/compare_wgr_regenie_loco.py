#!/usr/bin/env python3
# /// script
# dependencies = [
#   "numpy",
#   "pandas",
#   "pyarrow",
# ]
# ///
"""
Compare Empiroar WGR LOCO offsets vs REGENIE Step 1 .loco for one sample set.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare WGR LOCO offsets to REGENIE .loco output."
    )
    parser.add_argument("--wgr-sample-dir", required=True, help="WGR sample_set directory")
    parser.add_argument("--phenotype-id", required=True, help="Phenotype ID to compare")
    parser.add_argument("--regenie-loco-file", required=True, help="REGENIE .loco file")
    parser.add_argument("--out-csv", required=True, help="Path to write merged comparison CSV")
    parser.add_argument(
        "--chrom",
        default="chr21",
        help="Chromosome partition to compare (default: chr21)",
    )
    parser.add_argument(
        "--min-pearson-r",
        type=float,
        default=0.99,
        help="Minimum Pearson r required for pass",
    )
    return parser.parse_args()


def _normalize_sample_id(value: object) -> str:
    text = str(value).strip()
    if "_" in text:
        return text.split("_")[-1]
    return text


def load_wgr_loco(sample_dir: Path, phenotype_id: str, chrom: str) -> pd.DataFrame:
    dataset = ds.dataset(str(sample_dir), format="parquet", partitioning="hive")
    table = dataset.to_table()
    frame = table.to_pandas()

    if "phenotype_id" in frame.columns:
        frame = frame[frame["phenotype_id"].astype(str) == phenotype_id].copy()
    if "chrom" in frame.columns:
        frame = frame[frame["chrom"].astype(str) == chrom].copy()
    elif "chromosome" in frame.columns:
        frame = frame[frame["chromosome"].astype(str) == chrom].copy()

    if frame.empty:
        raise ValueError(
            f"No WGR rows for phenotype={phenotype_id}, chrom={chrom} in {sample_dir}"
        )

    sample_col = next(
        (c for c in ["sample_id", "IID", "id", "ID"] if c in frame.columns), None
    )
    if sample_col is None:
        raise ValueError(f"WGR LOCO missing sample id column in {sample_dir}")

    offset_col = next(
        (c for c in ["loco_offset", "LOCO_OFFSET", "offset"] if c in frame.columns), None
    )
    if offset_col is None:
        raise ValueError(f"WGR LOCO missing offset column in {sample_dir}")

    out = frame[[sample_col, offset_col]].copy()
    out.columns = ["sample_id", "wgr_loco_offset"]
    out["sample_id"] = out["sample_id"].map(_normalize_sample_id)
    out["wgr_loco_offset"] = pd.to_numeric(out["wgr_loco_offset"], errors="coerce")
    out = out.dropna(subset=["wgr_loco_offset"])
    return out


def load_regenie_loco(loco_file: Path, chrom: str) -> pd.DataFrame:
    if not loco_file.exists():
        raise FileNotFoundError(f"REGENIE LOCO not found: {loco_file}")

    frame = pd.read_csv(loco_file, sep=r"\s+", engine="python")
    if frame.empty:
        raise ValueError(f"REGENIE LOCO file is empty: {loco_file}")

    first_col = frame.columns[0]
    if first_col in {"FID_IID", "sample_id"}:
        chrom_value = chrom.replace("chr", "")
        row = frame[frame.iloc[:, 0].astype(str) == chrom_value]
        if row.empty:
            raise ValueError(f"Chromosome {chrom} not found in REGENIE LOCO {loco_file}")
        row = row.iloc[0]
        values = []
        for col in frame.columns[1:]:
            values.append((_normalize_sample_id(col), pd.to_numeric(row[col], errors="coerce")))
        out = pd.DataFrame(values, columns=["sample_id", "regenie_loco_offset"])
        out = out.dropna(subset=["regenie_loco_offset"])
        return out

    raise ValueError(f"Unsupported REGENIE LOCO format in {loco_file}")


def main() -> int:
    args = parse_args()
    wgr_df = load_wgr_loco(Path(args.wgr_sample_dir), args.phenotype_id, args.chrom)
    regenie_df = load_regenie_loco(Path(args.regenie_loco_file), args.chrom)

    merged = wgr_df.merge(regenie_df, on="sample_id", how="inner")
    if len(merged) < 2:
        raise ValueError(
            f"Need >=2 overlapping samples for correlation; found {len(merged)}"
        )

    x = merged["regenie_loco_offset"].to_numpy(dtype=np.float64)
    y = merged["wgr_loco_offset"].to_numpy(dtype=np.float64)
    r_val = float(np.corrcoef(x, y)[0, 1])
    merged.to_csv(args.out_csv, index=False)

    print(f"Overlap samples: {len(merged)}")
    print(f"Pearson r (LOCO offsets): {r_val:.6f}")
    print(f"Merged CSV: {args.out_csv}")
    if not np.isfinite(r_val) or r_val < args.min_pearson_r:
        raise ValueError(
            f"Pearson r {r_val} is below required minimum {args.min_pearson_r}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

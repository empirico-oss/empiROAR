#!/usr/bin/env python3
# /// script
# dependencies = [
#   "numpy",
#   "pandas",
#   "pyarrow",
#   "matplotlib",
# ]
# ///
"""
Scatter-plot Empiroar WGR LOCO offsets vs REGENIE Step 1 .loco for each population.
"""

from __future__ import annotations

import argparse
import subprocess
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.dataset as ds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot WGR LOCO offsets vs REGENIE .loco per population."
    )
    parser.add_argument(
        "--wgr-root",
        required=True,
        help="Empiroar LOCO output root (contains sample_set_id=... dirs)",
    )
    parser.add_argument(
        "--regenie-root",
        required=True,
        help="REGENIE output root (contains sample_set_id=... dirs)",
    )
    parser.add_argument("--phenotype-id", required=True, help="Phenotype ID to compare")
    parser.add_argument(
        "--chrom", default="chr21", help="Chromosome partition to compare (default: chr21)"
    )
    parser.add_argument(
        "--pops",
        default="pop1,pop2,pop3",
        help="Comma-separated population list (default: pop1,pop2,pop3)",
    )
    parser.add_argument("--output", default=None, help="Output PNG path (default: auto)")
    parser.add_argument("--description", default="", help="Short description for plot title")
    return parser.parse_args()


def _normalize_sample_id(value: object) -> str:
    text = str(value).strip()
    if "_" in text:
        return text.split("_")[-1]
    return text


def load_wgr_loco(sample_dir: Path, phenotype_id: str, chrom: str) -> pd.DataFrame:
    dataset = ds.dataset(str(sample_dir), format="parquet", partitioning="hive")
    frame = dataset.to_table().to_pandas()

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
    offset_col = next(
        (c for c in ["loco_offset", "LOCO_OFFSET", "offset"] if c in frame.columns), None
    )
    if sample_col is None or offset_col is None:
        raise ValueError(f"Missing sample_id or offset column in {sample_dir}")

    out = frame[[sample_col, offset_col]].copy()
    out.columns = ["sample_id", "wgr_loco_offset"]
    out["sample_id"] = out["sample_id"].map(_normalize_sample_id)
    out["wgr_loco_offset"] = pd.to_numeric(out["wgr_loco_offset"], errors="coerce")
    return out.dropna(subset=["wgr_loco_offset"])


def load_regenie_loco(loco_file: Path, chrom: str) -> pd.DataFrame:
    frame = pd.read_csv(loco_file, sep=r"\s+", engine="python")
    chrom_value = chrom.replace("chr", "")
    row = frame[frame.iloc[:, 0].astype(str) == chrom_value]
    if row.empty:
        raise ValueError(f"Chromosome {chrom} not found in {loco_file}")
    row = row.iloc[0]
    values = [
        (_normalize_sample_id(col), pd.to_numeric(row[col], errors="coerce"))
        for col in frame.columns[1:]
    ]
    out = pd.DataFrame(values, columns=["sample_id", "regenie_loco_offset"])
    return out.dropna(subset=["regenie_loco_offset"])


def main() -> None:
    args = parse_args()
    wgr_root = Path(args.wgr_root)
    regenie_root = Path(args.regenie_root)
    pops = [p.strip() for p in args.pops.split(",")]

    fig, axes = plt.subplots(1, len(pops), figsize=(6 * len(pops), 5), squeeze=False)

    for i, pop in enumerate(pops):
        ax = axes[0, i]
        wgr_dir = wgr_root / f"sample_set_id={pop}"
        loco_file = regenie_root / f"sample_set_id={pop}" / "step1" / "out_regenie_step1_1.loco"

        wgr_df = load_wgr_loco(wgr_dir, args.phenotype_id, args.chrom)
        reg_df = load_regenie_loco(loco_file, args.chrom)
        merged = wgr_df.merge(reg_df, on="sample_id", how="inner")

        x = merged["regenie_loco_offset"].to_numpy(dtype=np.float64)
        y = merged["wgr_loco_offset"].to_numpy(dtype=np.float64)
        r_val = float(np.corrcoef(x, y)[0, 1]) if len(x) > 1 else float("nan")

        ax.scatter(x, y, s=8, alpha=0.6, edgecolors="none")

        lo = min(x.min(), y.min())
        hi = max(x.max(), y.max())
        margin = (hi - lo) * 0.02
        ax.plot([lo - margin, hi + margin], [lo - margin, hi + margin], "k--", lw=0.8)

        ax.set_xlabel("REGENIE LOCO offset")
        ax.set_ylabel("Empiroar WGR LOCO offset")
        ax.set_title(f"{pop}  (n={len(merged)}, r={r_val:.6f})")
        ax.set_aspect("equal", adjustable="datalim")

    git_hash = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True,
    ).stdout.strip() or "unknown"
    today = date.today().isoformat()
    title_lines = [
        f"{today}  git:{git_hash}",
        f"WGR LOCO offsets: Empiroar vs REGENIE",
        f"phenotype={args.phenotype_id}  chrom={args.chrom}",
    ]
    if args.description:
        title_lines.append(args.description)
    fig.suptitle("\n".join(title_lines), fontsize=11)
    fig.tight_layout()

    out_path = args.output or f"wgr_vs_regenie_loco_{args.phenotype_id}_{args.chrom}.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

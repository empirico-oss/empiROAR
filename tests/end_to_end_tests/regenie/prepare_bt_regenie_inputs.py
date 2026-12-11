#!/usr/bin/env python3
# /// script
# dependencies = [
#   "pyarrow",
# ]
# ///
"""
Prepare REGENIE Step 1/2 tabular inputs for single-phenotype tests (BT or QT).

Outputs:
  - phenotype file: FID IID <phenotype_id>
  - covariate file: FID IID <all covariates except ids>
  - optional sample keep file: FID IID
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pyarrow as pa
import pyarrow.dataset as ds


ID_CANDIDATES = ("sample_id", "IID", "id", "ID", "eid", "EID")
PREFERRED_BT_COVARIATES = (
    "EstimatedAge",
    "EstimatedAge2",
    "Sex",
    "GenotypingBatch_Hash1",
    "GenotypingBatch_Hash2",
    "GenotypingBatch_Hash3",
    "GenotypingBatch_Hash4",
    "AssessmentCentre_Hash1",
    "AssessmentCentre_Hash2",
    "AssessmentCentre_Hash3",
    "AssessmentCentre_Hash4",
    "AssessmentCentre_Hash5",
    "AssessmentCentre_Hash6",
    "AssessmentCentre_Hash7",
    "AssessmentCentre_Hash8",
    "PC1",
    "PC2",
    "PC3",
    "PC4",
    "PC5",
    "PC6",
    "PC7",
    "PC8",
    "PC9",
    "PC10",
)


def _read_fam_pairs(fam_path: Path) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    with fam_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            pairs.append((parts[0], parts[1]))
    if not pairs:
        raise ValueError(f"No sample IDs found in FAM: {fam_path}")
    return pairs


def _pick_id_column(schema: pa.Schema, dataset_name: str) -> str:
    names = set(schema.names)
    for candidate in ID_CANDIDATES:
        if candidate in names:
            return candidate
    raise ValueError(
        f"{dataset_name} missing sample id column; expected one of {ID_CANDIDATES}, "
        f"found columns: {schema.names}"
    )


def _table_for_ids(
    parquet_dir: Path,
    required_columns: list[str],
    id_column: str,
    iids: list[str],
) -> pa.Table:
    dataset = ds.dataset(str(parquet_dir), format="parquet", partitioning="hive")
    missing_cols = [col for col in required_columns if col not in dataset.schema.names]
    if missing_cols:
        raise ValueError(
            f"Missing required columns in {parquet_dir}: {missing_cols}. "
            f"Available: {dataset.schema.names}"
        )

    scanner = dataset.scanner(
        columns=required_columns,
        filter=ds.field(id_column).cast(pa.string()).isin(iids),
    )
    table = scanner.to_table()
    if table.num_rows == 0:
        raise ValueError(f"No matching rows in {parquet_dir} for provided sample IDs")
    return table


def _table_to_rows_by_iid(table: pa.Table, iid_col: str) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    py = table.to_pydict()
    n = table.num_rows
    for idx in range(n):
        iid = str(py[iid_col][idx])
        out[iid] = {col: py[col][idx] for col in py}
    return out


def _stringify(value: object) -> str:
    if value is None:
        return "NA"
    text = str(value)
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return "NA"
    try:
        f = float(text)
        if f == int(f):
            return str(int(f))
    except (ValueError, OverflowError):
        pass
    return text


def _write_tsv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter=" ")
        writer.writerow(header)
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build REGENIE input files from phenotype/covariate parquet inputs."
    )
    parser.add_argument(
        "--trait",
        choices=("bt", "qt"),
        default="bt",
        help="Trait mode: bt (binary) or qt (quantitative; no case/control remapping).",
    )
    parser.add_argument("--fam", required=True, help="Path to sample-set FAM file")
    parser.add_argument(
        "--phenotype-parquet-dir",
        required=True,
        help="Path to phenotype parquet directory",
    )
    parser.add_argument(
        "--covariate-parquet-dir",
        required=True,
        help="Path to covariate parquet directory",
    )
    parser.add_argument(
        "--phenotype-id",
        required=True,
        help="Phenotype column to emit for REGENIE phenotype file",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for generated REGENIE inputs",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    trait = args.trait
    fam_path = Path(args.fam)
    phenotype_dir = Path(args.phenotype_parquet_dir)
    covariate_dir = Path(args.covariate_parquet_dir)
    out_dir = Path(args.out_dir)

    fam_pairs = _read_fam_pairs(fam_path)
    iids = [iid for _, iid in fam_pairs]

    pheno_dataset = ds.dataset(str(phenotype_dir), format="parquet", partitioning="hive")
    pheno_id_col = _pick_id_column(pheno_dataset.schema, "Phenotype parquet")
    pheno_table = _table_for_ids(
        phenotype_dir, [pheno_id_col, args.phenotype_id], pheno_id_col, iids
    )
    pheno_rows = _table_to_rows_by_iid(pheno_table, pheno_id_col)

    cov_dataset = ds.dataset(str(covariate_dir), format="parquet", partitioning="hive")
    cov_id_col = _pick_id_column(cov_dataset.schema, "Covariate parquet")
    cov_cols = [c for c in PREFERRED_BT_COVARIATES if c in cov_dataset.schema.names]
    if not cov_cols:
        cov_cols = [c for c in cov_dataset.schema.names if c != cov_id_col]
    cov_table = _table_for_ids(covariate_dir, [cov_id_col, *cov_cols], cov_id_col, iids)
    cov_rows = _table_to_rows_by_iid(cov_table, cov_id_col)

    phenotype_out = out_dir / "phenotype.txt"
    covariate_out = out_dir / "covariates.txt"
    keep_out = out_dir / "keep_samples.txt"

    pheno_file_rows: list[list[str]] = []
    cov_file_rows: list[list[str]] = []
    keep_rows: list[list[str]] = []

    raw_pheno_values: list[str] = []
    for _, iid in fam_pairs:
        ph = pheno_rows.get(iid)
        if ph is None:
            continue
        v = _stringify(ph.get(args.phenotype_id))
        if v != "NA":
            raw_pheno_values.append(v)

    has_zero = any(v == "0" for v in raw_pheno_values)
    has_two = any(v == "2" for v in raw_pheno_values)
    use_cc12_remap = trait == "bt" and has_two and not has_zero

    for fid, iid in fam_pairs:
        ph = pheno_rows.get(iid)
        cv = cov_rows.get(iid)
        if ph is None or cv is None:
            # Keep exact sample alignment with FAM; missing rows are encoded as NA.
            pheno_val = "NA"
            cov_vals = ["NA" for _ in cov_cols]
        else:
            pheno_val = _stringify(ph.get(args.phenotype_id))
            if use_cc12_remap:
                if pheno_val == "1":
                    pheno_val = "0"
                elif pheno_val == "2":
                    pheno_val = "1"
            cov_vals = [_stringify(cv.get(col)) for col in cov_cols]

        pheno_file_rows.append([fid, iid, pheno_val])
        cov_file_rows.append([fid, iid, *cov_vals])
        if pheno_val != "NA" and "NA" not in cov_vals:
            keep_rows.append([fid, iid])

    _write_tsv(phenotype_out, ["FID", "IID", args.phenotype_id], pheno_file_rows)
    _write_tsv(covariate_out, ["FID", "IID", *cov_cols], cov_file_rows)
    _write_tsv(keep_out, ["FID", "IID"], keep_rows)

    print(f"Wrote phenotype file: {phenotype_out}")
    print(f"Wrote covariate file: {covariate_out}")
    print(f"Wrote keep file: {keep_out}")
    print(f"Samples in FAM: {len(fam_pairs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

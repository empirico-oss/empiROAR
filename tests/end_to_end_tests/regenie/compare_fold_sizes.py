#!/usr/bin/env python3
# /// script
# dependencies = [
#   "numpy",
# ]
# ///
"""
Compare CV fold sizes between Empiroar WGR metadata and REGENIE Step 1 log.

Extracts fold information from:
  - Empiroar: WGR metadata JSONL (valid_per_fold, per_phenotype_fold_info)
  - REGENIE: Step 1 log (n_samples in analysis, CV folds, block count)

Reports whether the sample counts and fold structure are consistent.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--empiroar-metadata", required=True, help="WGR metadata JSONL file")
    parser.add_argument("--regenie-log", required=True, help="REGENIE step1 .log file")
    parser.add_argument("--phenotype-id", help="Phenotype ID to compare (default: first found)")
    return parser.parse_args()


def parse_empiroar_metadata(path: str, phenotype_id: str | None) -> dict:
    with open(path) as f:
        meta = json.loads(f.read())

    result: dict = {
        "intersected_count": meta.get("global_sample_intersection", {}).get("intersected_count"),
        "per_phenotype": {},
    }

    gsi = meta.get("global_sample_intersection", {})
    for pp in gsi.get("per_phenotype", []):
        pid = pp.get("phenotype_id", "")
        result["per_phenotype"][pid] = {
            "non_null_count": pp.get("non_null_count"),
            "n_cases": pp.get("n_cases"),
            "n_controls": pp.get("n_controls"),
        }

    for ss in meta.get("sample_sets", []):
        for psc in ss.get("phenotype_sample_counts", []):
            pid = psc.get("phenotype_id", "")
            entry = result["per_phenotype"].setdefault(pid, {})
            entry["valid_per_fold"] = psc.get("valid_per_fold", [])
            entry["missing_per_fold"] = psc.get("missing_per_fold", [])
            entry["missingness_rate"] = psc.get("missingness_rate")
            dims = psc.get("dimensions", {})
            if dims:
                entry["n_valid_samples"] = dims.get("n_valid_samples")
                entry["n_missing_samples"] = dims.get("n_missing_samples")

    if phenotype_id and phenotype_id in result["per_phenotype"]:
        result["selected_phenotype"] = phenotype_id
    elif result["per_phenotype"]:
        result["selected_phenotype"] = next(iter(result["per_phenotype"]))
    else:
        result["selected_phenotype"] = None

    return result


def parse_regenie_log(path: str) -> dict:
    text = Path(path).read_text()
    result: dict = {}

    m = re.search(r"number of individuals used in analysis = (\d+)", text)
    if m:
        result["n_analysis"] = int(m.group(1))

    m = re.search(r"# CV folds\s*:\s*\[(\d+)\]", text)
    if m:
        result["cv_folds"] = int(m.group(1))

    m = re.search(r"# blocks\s*:\s*\[(\d+)\]", text)
    if m:
        result["n_blocks"] = int(m.group(1))

    m = re.search(r"(\d+) cases and (\d+) controls", text)
    if m:
        result["n_cases"] = int(m.group(1))
        result["n_controls"] = int(m.group(2))

    m = re.search(r"ridge data_l0\s*:\s*\[\s*(\d+)\s*:", text)
    if m:
        result["n_lambdas"] = int(m.group(1))

    m = re.search(r"number of genotyped individuals remaining in the analysis = (\d+)", text)
    if m:
        result["n_genotyped_in_analysis"] = int(m.group(1))

    for m in re.finditer(r"(\d+\.\d+)\s*:\s*Rsq = ([\d.]+).*?$", text, re.MULTILINE):
        result.setdefault("ridge_results", []).append({
            "lambda": float(m.group(1)),
            "rsq": float(m.group(2)),
        })

    m = re.search(r"([\d.]+)\s*<- min value", text)
    if m:
        result["selected_lambda"] = float(m.group(1))

    return result


def main() -> None:
    args = parse_args()
    empiroar = parse_empiroar_metadata(args.empiroar_metadata, args.phenotype_id)
    regenie = parse_regenie_log(args.regenie_log)

    print("=" * 60)
    print("Fold Size Diagnostic Comparison")
    print("=" * 60)

    print(f"\nEmpiroar intersected count: {empiroar['intersected_count']}")
    print(f"REGENIE n_analysis:         {regenie.get('n_analysis')}")

    match = empiroar["intersected_count"] == regenie.get("n_analysis")
    print(f"Sample count match:         {'YES' if match else 'NO'}")

    pid = empiroar.get("selected_phenotype")
    if pid:
        pp = empiroar["per_phenotype"].get(pid, {})
        print(f"\nPhenotype: {pid}")
        print(f"  Empiroar non_null_count:  {pp.get('non_null_count')}")
        print(f"  Empiroar n_cases:         {pp.get('n_cases')}")
        print(f"  Empiroar n_controls:      {pp.get('n_controls')}")
        print(f"  REGENIE  n_cases:         {regenie.get('n_cases')}")
        print(f"  REGENIE  n_controls:      {regenie.get('n_controls')}")

        cases_match = pp.get("n_cases") == regenie.get("n_cases")
        controls_match = pp.get("n_controls") == regenie.get("n_controls")
        print(f"  Cases match:              {'YES' if cases_match else 'NO'}")
        print(f"  Controls match:           {'YES' if controls_match else 'NO'}")

        vpf = pp.get("valid_per_fold", [])
        if vpf:
            print(f"  Empiroar valid_per_fold:  {vpf}")
            print(f"  Empiroar fold total:      {sum(vpf)}")

    print(f"\nREGENIE CV folds:           {regenie.get('cv_folds')}")
    print(f"REGENIE n_blocks:           {regenie.get('n_blocks')}")
    print(f"REGENIE selected lambda:    {regenie.get('selected_lambda')}")

    if regenie.get("ridge_results"):
        print("\nREGENIE ridge results:")
        for rr in regenie["ridge_results"]:
            print(f"  lambda={rr['lambda']:.2f}  Rsq={rr['rsq']:.6f}")

    print()
    if match and (not pid or (cases_match and controls_match)):
        print("DIAGNOSTIC: CONSISTENT -- sample counts and case/control splits match")
    else:
        print("DIAGNOSTIC: MISMATCH DETECTED -- investigate further")


if __name__ == "__main__":
    main()

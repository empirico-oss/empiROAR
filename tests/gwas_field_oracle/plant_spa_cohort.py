#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Replay the planted SPA cohort as a PLINK fileset plus phenotype/covariate files.

Same planting function as ``refresh_spa_effects.py``. Does not invoke an
association binary. ``cargo test`` calls this to rebuild the dosages whose
hash is checked in; it does not call the refresh script.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))


def _load_refresh():
    path = Path(__file__).with_name("refresh_spa_effects.py")
    spec = importlib.util.spec_from_file_location("refresh_spa_effects", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-fraction", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    refresh = _load_refresh()
    cohort = refresh.plant_cohort(args.case_fraction, args.seed)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    prefix = refresh.write_inputs(out, cohort)
    # FASTA whose span at each site is REF, for convert --reference.
    length = max(site["position"] for site in cohort["sites"])
    sequence = ["N"] * length
    for site in cohort["sites"]:
        sequence[site["position"] - 1] = site["ref"]
    fasta = ">1\n" + "".join(sequence) + "\n"
    (out / "ref.fa").write_text(fasta)
    width = length
    header_len = len(">1\n")
    (out / "ref.fa.fai").write_text(f"1\t{width}\t{header_len}\t{width}\t{width + 1}\n")
    document = {
        "dosage_hash": refresh.dosage_hash(cohort["dosages"]),
        "bed": str(prefix.with_suffix(".bed")),
        "bim": str(prefix.with_suffix(".bim")),
        "fam": str(prefix.with_suffix(".fam")),
        "pheno": str(out / "pheno.txt"),
        "covar": str(out / "covar.txt"),
        "fasta": str(out / "ref.fa"),
        "n": int(cohort["phenotype"].shape[0]),
        "sample_ids": cohort["sample_ids"],
        "phenotype": [int(v) for v in cohort["phenotype"]],
        "covariate": [float(v) for v in cohort["covariate"]],
    }
    (out / "plant.json").write_text(json.dumps(document) + "\n")
    print(out / "plant.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

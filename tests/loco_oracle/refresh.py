"""Refresh the genotype manifest from the checked-in tree.

Writes ``fixtures/cohort_manifest.json`` and, under ``--work``, the PLINK and
REGENIE input layouts. Does not write ``expected_qt_effects.json`` or
``expected_loco.json``. Those belong to W-qt-loco.

A missing msprime is a non-zero exit only when ``--author`` is passed: CI
reads the checked-in tree and does not re-author it. A missing simulation
extension is always a non-zero exit. This script does not invoke PLINK or
REGENIE. A later stream that does must exit non-zero when either binary is
missing. There is no ``--allow-missing-tools``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from author_trees import DEFAULT_TREES, AuthorFailed, author
from genotype_source import GenotypeSourceFailed, load, write_manifest
from plant import plant
from project_plink import write_inputs as write_plink
from project_regenie import write_inputs as write_regenie

HERE = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trees", type=Path, default=DEFAULT_TREES)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="genotype manifest path (default: WORK/cohort_manifest.json). Not a snapshot.",
    )
    parser.add_argument(
        "--author",
        action="store_true",
        help="re-author the .trees file first; missing msprime exits non-zero",
    )
    args = parser.parse_args(argv)
    if args.author:
        try:
            author(args.trees)
        except AuthorFailed as exc:
            print(f"ERROR: tree author failed: {exc}", file=sys.stderr)
            return 1
    if not args.trees.is_file():
        print(
            f"ERROR: {args.trees} is missing. Run with --author (requires msprime) "
            "or restore the checked-in fixture. A missing tree is not a skip.",
            file=sys.stderr,
        )
        return 1
    try:
        genotypes = load(args.trees, args.work / "roar")
    except GenotypeSourceFailed as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    cohort = plant(genotypes.matrix, noise_scale=0.25)
    manifest_path = args.manifest or (args.work / "cohort_manifest.json")
    write_manifest(manifest_path, genotypes)
    plink = write_plink(args.work / "plink", cohort)
    regenie = write_regenie(
        args.work / "regenie", cohort, bed_prefix=plink["bed"].with_suffix("")
    )
    print(
        f"manifest={manifest_path} sites={genotypes.matrix.n_sites} "
        f"cases={cohort.case_count} swap={genotypes.swapped_variant_ids or 'none'} "
        f"plink={plink['bed']} regenie={regenie['pheno']}"
    )
    print(
        "PLINK and REGENIE were not invoked. A later stream that invokes either "
        "must exit non-zero when the binary is missing. No --allow-missing-tools."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run the SuSiEx reference oracle.

See README.md. The short version: simulate a multi-ancestry cohort, run
`convert`, `gwas` and `experimental finemap-susiex --export-susiex-inputs`
through the empiroar binary, run the SuSiEx reference binary on exactly the
exported inputs, and gate the two fits against each other.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import tempfile
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "tests", "oracle_harness"))

from empiroar_oracle.tools import (  # noqa: E402
    CheckResult,
    Status,
    Toolchain,
    build_empiroar,
    failed,
    ok,
    report,
    skipped,
)

REQUIRED_MODULES = ("numpy", "pyarrow")

FIXTURE_FILES = ("manifest.json", "ref.summary", "ref.cs", "ref.snp")


def missing_dependency() -> str | None:
    for module in REQUIRED_MODULES:
        try:
            importlib.import_module(module)
        except ImportError as error:
            return f"{module} is not importable ({error})"
    return None


def save_fixture(region_dir: str, dest: str, params: dict[str, str], ref) -> None:
    os.makedirs(dest, exist_ok=True)
    for name in os.listdir(region_dir):
        if name in FIXTURE_FILES or (name.startswith("pop") and "_plink2" not in name):
            shutil.copy2(os.path.join(region_dir, name), os.path.join(dest, name))
    with open(os.path.join(dest, "reference.json"), "w") as fh:
        json.dump(
            {
                "susiex_flags": params,
                "status": ref.status,
                "n_sig": ref.n_sig,
                "iterations": ref.iterations,
            },
            fh,
            indent=2,
        )
        fh.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--empiroar", help="prebuilt empiroar binary (default: build debug)"
    )
    parser.add_argument("--work", help="working directory (default: a temporary one)")
    parser.add_argument("--case", action="append", help="run only these cases")
    parser.add_argument(
        "--save-fixtures",
        metavar="DIR",
        help="copy the fixture cases' exports and reference outputs to DIR",
    )
    parser.add_argument("--allow-all-skipped", action="store_true")
    args = parser.parse_args()

    tally: Counter[Status] = Counter({s: 0 for s in Status})

    def record(result: CheckResult) -> None:
        tally[result.status] += 1
        print(result.line())

    problem = missing_dependency()
    if problem:
        record(CheckResult("susiex oracle", Status.SKIPPED, problem))
        return report(tally, args.allow_all_skipped)

    from susiex_oracle.cases import CASES, COHORTS
    from susiex_oracle.cohort import write_cohort
    from susiex_oracle.compare import compare_region
    from susiex_oracle.ld import LD_TOL, compare_ld
    from susiex_oracle.port import convert_and_gwas, finemap
    from susiex_oracle.reference import (
        SUSIEX_COMMIT,
        ReferenceUnavailable,
        locate_or_build,
        run_reference,
    )

    cases = [c for c in CASES if not args.case or c.name in args.case]
    if not cases:
        raise SystemExit(f"no case matches {args.case}")

    work = args.work or tempfile.mkdtemp(prefix="susiex-oracle-")
    os.makedirs(work, exist_ok=True)
    binary = args.empiroar or build_empiroar(REPO_ROOT)
    tools = Toolchain.discover([("plink2", "PLINK2")])
    try:
        susiex = locate_or_build(os.path.join(work, "susiex-build"))
        print(f"SuSiEx {SUSIEX_COMMIT[:7]}: {susiex}")
    except ReferenceUnavailable as why:
        susiex = None
        print(f"SuSiEx unavailable: {why}")
    print(f"empiroar: {binary}\n{tools.summary()}\nwork: {work}\n")

    prepared: dict[str, tuple] = {}
    for case in cases:
        print(f"== {case.name} ({case.cohort}, {case.phenotype}) ==")
        if case.cohort not in prepared:
            cohort_dir = os.path.join(work, "cohorts", case.cohort)
            spec = COHORTS[case.cohort]
            cohort = write_cohort(spec, cohort_dir)
            roar, gwas = convert_and_gwas(binary, cohort, cohort_dir)
            prepared[case.cohort] = (spec, cohort, roar, gwas)
        spec, cohort, roar, gwas = prepared[case.cohort]
        sample_sets = [p.name for p in spec.populations]

        case_dir = os.path.join(work, "cases", case.name)
        shutil.rmtree(case_dir, ignore_errors=True)
        try:
            port = finemap(
                binary,
                cohort,
                roar,
                gwas,
                case_dir,
                case.phenotype,
                [locus.region for locus in spec.loci],
                case.params.port_flags(),
            )
        except RuntimeError as error:
            record(failed(f"{case.name} empiroar run", str(error)))
            continue

        for description, predicate in case.requires:
            if predicate(port.regions):
                record(ok(f"{case.name} precondition: {description}"))
            else:
                record(failed(f"{case.name} precondition", f"expected: {description}"))

        for region_id in port.regions:
            region_dir = port.region_dir(region_id)
            if case.check_ld:
                plink2 = tools.get("plink2")
                for k, sample_set in enumerate(sample_sets, start=1):
                    name = f"{case.name} {region_id} LD {sample_set} vs plink2"
                    if plink2 is None:
                        record(skipped(name, "plink2"))
                        continue
                    err = compare_ld(plink2, cohort, region_dir, sample_set, k)
                    if err > LD_TOL:
                        record(failed(name, f"max |r| error {err:.3g} > {LD_TOL:g}"))
                    else:
                        result = ok(name)
                        result.detail = f"max |r| error {err:.2g}"
                        record(result)
            if susiex is None:
                record(skipped(f"{case.name} {region_id} fit", "SuSiEx"))
                continue
            flags = case.params.reference_flags()
            ref = run_reference(susiex, region_dir, flags)
            for result in compare_region(case.name, region_id, port, ref, sample_sets):
                record(result)
            if case.fixture and args.save_fixtures:
                save_fixture(
                    region_dir,
                    os.path.join(
                        args.save_fixtures, case.name, os.path.basename(region_dir)
                    ),
                    flags,
                    ref,
                )
        print()

    return report(tally, args.allow_all_skipped)


if __name__ == "__main__":
    sys.exit(main())

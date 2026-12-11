#!/usr/bin/env python3
"""Run the PGEN reference oracle.

See README.md. The short version: `cargo test -p empiroar-pgen` proves the byte
layout against the specification; this proves that real `plink2` agrees.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "tests", "oracle_harness"))

from empiroar_oracle.tools import (  # noqa: E402
    Status,
    Toolchain,
    build_empiroar,
    report,
    require_success,
    run,
)
from pgen_oracle import checks, fixtures  # noqa: E402

PGEN_TOOLS = (("plink2", "PLINK2"),)


def run_case(name: str, empiroar: str, root: str, plink2: str | None) -> list:
    workdir = os.path.join(root, name)
    os.makedirs(workdir, exist_ok=True)

    cohort = fixtures.COHORTS[name]()
    print(
        f"  {name}: {len(cohort.samples)} samples, {len(cohort.variants)} variants, "
        f"{cohort.missing_rate():.1%} missing"
    )

    source, detail = checks.make_fixture(cohort, workdir, plink2)
    if source is None:
        from empiroar_oracle.tools import CheckResult

        return [CheckResult("fixture", Status.SKIPPED, detail)]

    results = checks.check_ingest_matches_plink2(empiroar, source, cohort, workdir, plink2)
    if any(result.status is Status.FAIL for result in results):
        return results

    round_tripped = os.path.join(workdir, "reexported")
    results += checks.check_validate(round_tripped, plink2)
    results += checks.check_counts_match(round_tripped, source)
    results += checks.check_pgen_diff(round_tripped, source, workdir, plink2)
    results += checks.check_sizes(round_tripped, source)
    return results


def run_hard_calls(empiroar: str, root: str, plink2: str | None) -> list:
    """`--hard-calls file` over a fileset that carries dosage tracks."""
    return checks.check_erase_dosage_equality(
        empiroar, os.path.join(root, "hard_calls"), plink2, fixtures.dosage_cohort()
    )


def run_refusals(empiroar: str, root: str, plink2: str | None) -> list:
    """Filesets carrying tracks roar cannot represent, or no rule for their dosages."""
    workdir = os.path.join(root, "refusals")
    os.makedirs(workdir, exist_ok=True)
    return [
        checks.check_refusal(
            empiroar,
            os.path.join(workdir, "dosage"),
            plink2,
            fixtures.DOSAGE_VCF,
            ["dosage=DS"],
            "stores dosages as well as hard calls",
        ),
        checks.check_refusal(
            empiroar,
            os.path.join(workdir, "dosage_rule"),
            plink2,
            fixtures.DOSAGE_VCF,
            ["dosage=DS"],
            "--hard-calls dosage cannot be used",
            ["--hard-calls", "dosage"],
        ),
        checks.check_refusal(
            empiroar,
            os.path.join(workdir, "phase"),
            plink2,
            fixtures.PHASED_VCF,
            [],
            "hard-call phase",
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", help="keep the workspace here instead of a temp directory")
    parser.add_argument("--empiroar", help="use this binary instead of building one")
    parser.add_argument("--case", action="append", help="run only these cases")
    parser.add_argument(
        "--allow-all-skipped",
        action="store_true",
        help="exit zero even when no external tool was found",
    )
    parser.add_argument(
        "--skip-refusals",
        action="store_true",
        help="skip the refusal cases",
    )
    args = parser.parse_args()

    tools = Toolchain.discover(PGEN_TOOLS)
    print(f"External tools: {tools.summary()}")
    plink2 = tools.get("plink2")

    empiroar = args.empiroar or build_empiroar(REPO_ROOT)
    if not os.path.exists(empiroar):
        raise SystemExit(f"no empiroar binary at {empiroar}")

    root = args.workdir or tempfile.mkdtemp(prefix="empiroar-pgen-oracle.")
    os.makedirs(root, exist_ok=True)
    print(f"Oracle workspace: {root}\n")

    selected = [name for name in fixtures.COHORTS if not args.case or name in args.case]
    if not selected:
        raise SystemExit(f"no case matched {args.case}")

    tally = {status: 0 for status in Status}
    for name in selected:
        for result in run_case(name, empiroar, root, plink2):
            tally[result.status] += 1
            print(result.line())
        print()

    print("  hard calls")
    for result in run_hard_calls(empiroar, root, plink2):
        tally[result.status] += 1
        print(result.line())
    print()

    if not args.skip_refusals:
        print("  refusals")
        for result in run_refusals(empiroar, root, plink2):
            tally[result.status] += 1
            print(result.line())
        print()

    return report(tally, args.allow_all_skipped)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.TimeoutExpired as error:
        raise SystemExit(f"a tool did not finish in time: {error}") from error

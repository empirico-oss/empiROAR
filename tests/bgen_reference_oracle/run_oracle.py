#!/usr/bin/env python3
"""Run the BGEN reference oracle.

See README.md. The short version: `cargo test -p empiroar-bgen` is what proves
the byte layout against the specification; this proves that other tools agree.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bgen_oracle.cases import (  # noqa: E402
    CASES,
    EDGE_FIXTURES,
    build_fixture,
    check_bgenix_offsets,
    check_plink2_genotypes,
    check_qctool_reads,
    run_edge_fixture,
)
from bgen_oracle.tools import CheckResult, Status, Toolchain, require_success, run  # noqa: E402

REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)


def build_empiroar() -> str:
    """Build the debug CLI, as the other oracles do."""
    print("Building empiroar (debug)...")
    done = run(
        [
            "cargo",
            "build",
            "--manifest-path",
            os.path.join(REPO_ROOT, "Cargo.toml"),
            "-p",
            "empiroar-cli",
            "--bin",
            "empiroar",
        ]
    )
    problem = require_success(done, "cargo build")
    if problem:
        raise SystemExit(problem)
    return os.path.join(REPO_ROOT, "target", "debug", "empiroar")


def ingest(empiroar: str, bgen: str, dataset: str, workdir: str) -> CheckResult:
    """`convert --from bgen`, which every later check depends on."""
    command = [
        empiroar,
        "convert",
        "--from",
        "bgen",
        "--bgen",
        bgen,
        "--hard-calls",
        "probability",
        "--output",
        dataset,
        "--working-dir",
        os.path.join(workdir, "convert-work"),
        "--optimize-layout",
        "false",
    ]
    sample = f"{os.path.splitext(bgen)[0]}.sample"
    if os.path.exists(sample):
        command += ["--bgen-sample", sample]

    done = run(command)
    problem = require_success(done, "empiroar convert --from bgen")
    if problem:
        return CheckResult("empiroar ingest", Status.FAIL, problem)
    if not os.path.exists(os.path.join(dataset, "metadata.json")):
        return CheckResult(
            "empiroar ingest",
            Status.FAIL,
            "convert succeeded but wrote no metadata.json",
        )
    return CheckResult("empiroar ingest", Status.OK, "")


def export_round_trip(
    empiroar: str, dataset: str, workdir: str, tools: Toolchain
) -> list[CheckResult]:
    """`--to bgen`, then prove the other tools accept what we wrote."""
    written = os.path.join(workdir, "exported.bgen")
    done = run(
        [empiroar, "convert", "--to", "bgen", "--input", dataset, "--output", written]
    )
    problem = require_success(done, "empiroar convert --to bgen")
    if problem:
        return [CheckResult("empiroar export", Status.FAIL, problem)]

    results = [CheckResult("empiroar export", Status.OK, "")]
    # A file only empiroar can read is not a BGEN, so the export is checked by
    # the other implementations rather than by re-reading it ourselves.
    results.append(check_bgenix_offsets(written, dataset, tools))
    results.append(check_qctool_reads(written, tools))
    if tools.plink2:
        prefix = os.path.join(workdir, "exported_plink")
        done = run(
            [
                tools.plink2,
                "--bgen",
                written,
                "ref-first",
                "--make-bed",
                "--out",
                prefix,
            ]
        )
        problem = require_success(done, "plink2 reading our export")
        results.append(
            CheckResult("plink2 reads our export", Status.FAIL, problem)
            if problem
            else CheckResult("plink2 reads our export", Status.OK, "")
        )
    else:
        results.append(
            CheckResult("plink2 reads our export", Status.SKIPPED, "plink2 not found")
        )
    return results


def run_case(case, empiroar: str, root: str, tools: Toolchain) -> list[CheckResult]:
    workdir = os.path.join(root, case.name)
    os.makedirs(workdir, exist_ok=True)

    bgen, detail = build_fixture(case, workdir, tools)
    if bgen is None:
        return [CheckResult("fixture", Status.SKIPPED, detail)]

    dataset = os.path.join(workdir, "out.roar")
    results = [ingest(empiroar, bgen, dataset, workdir)]
    if results[0].status is Status.FAIL:
        return results

    results.append(check_bgenix_offsets(bgen, dataset, tools))
    results.append(
        check_plink2_genotypes(bgen, dataset, workdir, case, tools, empiroar)
    )
    results.append(check_qctool_reads(bgen, tools))
    if case.export_round_trip:
        results.extend(export_round_trip(empiroar, dataset, workdir, tools))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workdir", help="keep the workspace here instead of a temp directory"
    )
    parser.add_argument("--empiroar", help="use this binary instead of building one")
    parser.add_argument("--case", action="append", help="run only these cases")
    parser.add_argument(
        "--allow-all-skipped",
        action="store_true",
        help="exit zero even when no external tool was found",
    )
    parser.add_argument(
        "--allow-missing-tools",
        action="store_true",
        help="exit zero when the hard-call edge checks skip because plink2 or "
        "PLINK 1.9 is missing; without it a skipped edge check fails the run",
    )
    args = parser.parse_args()

    tools = Toolchain.discover()
    print(f"External tools: {tools.summary()}")

    empiroar = args.empiroar or build_empiroar()
    if not os.path.exists(empiroar):
        raise SystemExit(f"no empiroar binary at {empiroar}")

    root = args.workdir or tempfile.mkdtemp(prefix="empiroar-bgen-oracle.")
    os.makedirs(root, exist_ok=True)
    print(f"Oracle workspace: {root}\n")

    selected = [case for case in CASES if not args.case or case.name in args.case]
    edges = [edge for edge in EDGE_FIXTURES if not args.case or edge.name in args.case]
    if not selected and not edges:
        raise SystemExit(f"no case matched {args.case}")

    tally = {status: 0 for status in Status}
    # (name, checks, whether a skip there fails the run)
    runs = [
        (case.name, lambda case=case: run_case(case, empiroar, root, tools), False)
        for case in selected
    ]
    runs += [
        (
            edge.name,
            lambda edge=edge: run_edge_fixture(edge, empiroar, root, tools),
            True,
        )
        for edge in edges
    ]
    required_skips = []
    for name, results, required in runs:
        print(f"  {name}")
        for result in results():
            tally[result.status] += 1
            print(result.line())
            if required and result.status is Status.SKIPPED:
                required_skips.append(f"{name}: {result.name} — {result.detail}")
        print()

    print(
        f"Summary: {tally[Status.OK]} OK, {tally[Status.SKIPPED]} SKIPPED, "
        f"{tally[Status.FAIL]} FAIL"
    )
    if tally[Status.FAIL]:
        return 1
    if required_skips:
        missing = "\n  " + "\n  ".join(required_skips)
        if not args.allow_missing_tools:
            print(
                "\nThe hard-call edge checks need plink2 and PLINK 1.9, and these did "
                f"not run:{missing}\nInstall the missing tool (PLINK 1.9: "
                "tests/end_to_end_tests/scripts/install_plink1.9.sh, or set "
                "PLINK_BIN), or pass --allow-missing-tools if a partial run is "
                "expected here.",
                file=sys.stderr,
            )
            return 1
        print(
            "\n--allow-missing-tools: these hard-call edge checks did not run and "
            f"are not counted as a pass:{missing}"
        )
    # Skips the override permitted are not "nothing compared": the guard below
    # is for runs that skipped for any other reason.
    other_skips = tally[Status.SKIPPED] - len(required_skips)
    if tally[Status.OK] == 0 and other_skips > 0 and not args.allow_all_skipped:
        print(
            "\nNothing was actually compared: every external check skipped. Install "
            "plink2, bgenix, or qctool, or pass --allow-all-skipped if that is "
            "expected here.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.TimeoutExpired as error:
        raise SystemExit(f"a tool did not finish in time: {error}") from error

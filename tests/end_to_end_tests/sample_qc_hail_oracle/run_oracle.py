#!/usr/bin/env python3
"""Run the sample-qc Hail oracle.

See README.md. `cargo test -p empiroar-variant-ops` proves the sample-qc
kernel against a dense count over every storage coding; this proves that the
metrics mean what `hl.sample_qc` means by them, on files both tools read.
"""

from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "tests", "oracle_harness"))

from empiroar_oracle.tools import (  # noqa: E402
    CheckResult,
    Status,
    Toolchain,
    build_empiroar,
    report,
)

#: `hail` is the reference implementation (it also needs a JVM, which
#: `hl.init` reports if absent); `pyarrow` reads the empiroar output back.
REQUIRED_MODULES = ("hail", "pyarrow")


def missing_dependency() -> str | None:
    for module in REQUIRED_MODULES:
        try:
            importlib.import_module(module)
        except ImportError as error:
            return f"{module} is not importable ({error})"
    return None


def skip_run(reason: str, allow_all_skipped: bool) -> int:
    tally = {status: 0 for status in Status}
    tally[Status.SKIPPED] = 1
    print(
        CheckResult("sample-qc hail oracle (whole run)", Status.SKIPPED, reason).line()
    )
    print()
    return report(tally, allow_all_skipped)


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
        help="exit zero even when the reference implementation is unavailable",
    )
    args = parser.parse_args()

    tools = Toolchain.discover((("java", "JAVA"),))
    print(f"External tools: {tools.summary()}")

    missing = missing_dependency()
    if missing is None and tools.get("java") is None:
        missing = "java not found (hail needs a JVM)"
    if missing:
        print("Reference implementation: unavailable\n")
        return skip_run(missing, args.allow_all_skipped)

    from sample_qc_oracle import hail_side
    from sample_qc_oracle.cases import CASES, Family, run_case

    empiroar = args.empiroar or build_empiroar(REPO_ROOT)
    if not os.path.exists(empiroar):
        raise SystemExit(f"no empiroar binary at {empiroar}")

    root = args.workdir or tempfile.mkdtemp(prefix="empiroar-sample-qc-oracle.")
    os.makedirs(root, exist_ok=True)
    print(f"Oracle workspace: {root}")

    hail_side.start(os.path.join(root, "hail"))
    print(f"Reference implementation: {hail_side.version()}\n")

    selected = [case for case in CASES if not args.case or case.name in args.case]
    if not selected:
        raise SystemExit(f"no case matched {args.case}")

    tally = {status: 0 for status in Status}
    for family in Family:
        cases = [case for case in selected if case.family is family]
        if not cases:
            continue
        print(f"{family.value} family ({len(cases)} case(s)):\n")
        for case in cases:
            print(f"  {case.name}: {case.description}")
            for result in run_case(case, empiroar, os.path.join(root, case.name)):
                tally[result.status] += 1
                print(result.line())
            print()

    return report(tally, args.allow_all_skipped)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.TimeoutExpired as error:
        raise SystemExit(f"a tool did not finish in time: {error}") from error

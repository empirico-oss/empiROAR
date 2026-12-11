#!/usr/bin/env python3
"""Run the trees reference oracle.

See README.md. The short version: `cargo test -p empiroar-simulation` proves the
decode against a second walk of the same tskit tree; this proves that an
implementation empiroar did not write agrees about the genotypes.
"""

from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "tests", "oracle_harness"))

from empiroar_oracle.tools import (  # noqa: E402
    CheckResult,
    Status,
    Toolchain,
    debug_empiroar,
    report,
    require_success,
    run,
)

#: Everything this oracle needs that a bare checkout does not guarantee.
#: `msprime` and `tskit` are the reference implementation, `pyarrow` is how the
#: ROAR output is read back. Both sides under test are reached through the
#: binary, so no empiroar Python package is required.
REQUIRED_MODULES = ("msprime", "tskit", "pyarrow")

#: `empiroar-convert`'s `trees` feature, which `--from trees` is behind and
#: which is off by default so the shipped binary carries no tskit. The shared
#: `build_empiroar` does not pass it, and a binary built without it parses
#: `--from trees` and then refuses the run by name, so this oracle builds its
#: own rather than taking the one the other oracles build.
TREES_FEATURE = "trees"


def missing_dependency() -> str | None:
    """The first required module that will not import, or `None`.

    Probed before `trees_oracle.cases` is imported, because that package pulls
    in msprime at module scope: a skip has to be reportable on a machine where
    importing it is the thing that fails.
    """
    for module in REQUIRED_MODULES:
        try:
            importlib.import_module(module)
        except ImportError as error:
            return f"{module} is not importable ({error})"
    return None


def build_empiroar_with_trees(repo_root: str) -> str:
    """Build the debug CLI with the tree-sequence reader in it, and return its path.

    Deliberately not a `features` parameter on the shared `build_empiroar`:
    every oracle writes into the same `target/debug/empiroar`, so this build
    both needs the feature and has to be the one that produced the binary the
    run then uses.
    """
    print(f"Building empiroar (debug, --features {TREES_FEATURE})...")
    done = run(
        [
            "cargo",
            "build",
            "--manifest-path",
            os.path.join(repo_root, "Cargo.toml"),
            "-p",
            "empiroar-cli",
            "--bin",
            "empiroar",
            "--features",
            TREES_FEATURE,
        ]
    )
    problem = require_success(done, "cargo build")
    if problem:
        raise SystemExit(problem)
    return debug_empiroar(repo_root)


def skip_run(reason: str, allow_all_skipped: bool) -> int:
    tally = {status: 0 for status in Status}
    tally[Status.SKIPPED] = 1
    print(CheckResult("trees oracle (whole run)", Status.SKIPPED, reason).line())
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

    # No external *binary* is needed: the independent implementation is tskit's
    # own VCF writer, which is a Python dependency. `Toolchain` is still
    # consulted so the run summary records the environment the way the other
    # oracles in this repository do.
    tools = Toolchain.discover(())
    print(f"External tools: {tools.summary()}")

    missing = missing_dependency()
    if missing:
        print("Reference implementation: unavailable\n")
        return skip_run(missing, args.allow_all_skipped)
    print(f"Reference implementation: {_versions()}")

    from trees_oracle.cases import CASES, Family, run_case  # noqa: E402

    empiroar = args.empiroar or build_empiroar_with_trees(REPO_ROOT)
    if not os.path.exists(empiroar):
        raise SystemExit(f"no empiroar binary at {empiroar}")

    root = args.workdir or tempfile.mkdtemp(prefix="empiroar-trees-oracle.")
    os.makedirs(root, exist_ok=True)
    print(f"Oracle workspace: {root}\n")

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


def _versions() -> str:
    import msprime
    import tskit

    return f"msprime {msprime.__version__}, tskit {tskit.__version__}"


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.TimeoutExpired as error:
        raise SystemExit(f"a tool did not finish in time: {error}") from error

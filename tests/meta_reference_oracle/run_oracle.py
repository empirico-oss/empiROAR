#!/usr/bin/env python3
"""Run the end-to-end meta oracle.

See README.md. The in-crate gates check the pooling code on its own; this
drives `empiroar meta` over a synthetic GWAS Parquet tree and checks what it
writes against a 50-digit reference (Tier 1) and a released PLINK 1.9
`--meta-analysis` binary (Tier 2).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ORACLE_DIR = Path(__file__).resolve().parent
REPO_ROOT = ORACLE_DIR.parents[1]
sys.path.insert(0, str(ORACLE_DIR))
sys.path.insert(0, str(REPO_ROOT / "tests" / "oracle_harness"))

import plink_meta as pm  # noqa: E402
from empiroar_oracle.tools import CheckResult, Status, build_empiroar, report  # noqa: E402

from meta_oracle import bounds, fixture, gwas_tree, tier1, tier2  # noqa: E402
from meta_oracle import report as summary  # noqa: E402
from meta_oracle.cases import CASES, run_meta  # noqa: E402

MAX_FAILURE_LINES = 25


def find_plink(explicit: str | None) -> tuple[str | None, str]:
    """PLINK 1.9 from ``--plink``, ``PLINK_BIN``, then ``PATH``.

    An explicit path that does not resolve, or any binary that is not PLINK
    1.9, is a hard error: only finding nothing on ``PATH`` can become a skip.
    """
    plink = pm.resolve_plink(explicit)
    if plink is None:
        return None, "PLINK 1.9 not found on PATH (plink1.9, plink)"
    return plink, pm.plink_version(plink)


def result_line(name: str, failures: list[str]) -> CheckResult:
    if not failures:
        return CheckResult(name, Status.OK)
    shown = failures[:MAX_FAILURE_LINES]
    more = len(failures) - len(shown)
    detail = f"{len(failures)} failure(s)\n" + "\n".join(f"        {f}" for f in shown)
    if more:
        detail += f"\n        ... {more} more"
    return CheckResult(name, Status.FAIL, detail)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--empiroar", help="use this binary instead of building one")
    parser.add_argument(
        "--plink", help="PLINK 1.9 binary (else PLINK_BIN, plink1.9, plink)"
    )
    parser.add_argument(
        "--workdir", help="keep the workspace here instead of a temp directory"
    )
    parser.add_argument(
        "--case", action="append", choices=sorted(CASES), help="run only these cases"
    )
    parser.add_argument(
        "--allow-skip",
        action="store_true",
        help="exit 0 when PLINK is not on PATH and Tier 2 is skipped; a skip is not a pass",
    )
    args = parser.parse_args()

    plink, plink_detail = find_plink(args.plink)
    print(
        f"PLINK: {plink_detail}"
        + (f" ({plink})" if plink else "; Tier 2 will be SKIPPED")
    )

    empiroar = args.empiroar or build_empiroar(str(REPO_ROOT))
    if not os.path.exists(empiroar):
        raise SystemExit(f"no empiroar binary at {empiroar}")

    root = Path(args.workdir or tempfile.mkdtemp(prefix="empiroar-meta-oracle."))
    root.mkdir(parents=True, exist_ok=True)
    print(f"Oracle workspace: {root}")

    fx = fixture.build()
    gwas_root = root / "gwas"
    shutil.rmtree(gwas_root, ignore_errors=True)
    try:
        n_files = gwas_tree.write_tree(gwas_root, fx)
    except RuntimeError as drift:
        raise SystemExit(str(drift)) from drift
    n_rows = sum(len(v.rows) for v in fx.variants)
    classes = Counter(v.case_class for v in fx.variants)
    print(
        f"Fixture: {len(fx.variants)} variants x {len(fx.cohorts)} cohorts "
        f"({', '.join(fx.cohorts)}), {n_rows} GWAS rows in {n_files} Parquet files, "
        f"{fx.excluded_rows()} rows must be excluded"
    )
    print(
        "  classes: "
        + ", ".join(f"{name} {n}" for name, n in sorted(classes.items()))
        + "\n"
    )

    tally = {status: 0 for status in Status}
    golden = result_line(
        "meta_oracle/bounds.py vs Bounds::for_case (mp/bounds.json)",
        bounds.check_golden(),
    )
    tally[golden.status] += 1
    print(golden.line() + "\n")
    t1_results: list[tier1.Tier1Result] = []
    t2_results: dict[str, tier2.Tier2Result | str] = {}
    for name in args.case or list(CASES):
        case = CASES[name]
        workdir = root / name
        print(f"  {name}: empiroar meta {' '.join(case.flags())}")
        try:
            output = run_meta(empiroar, gwas_root, case, workdir)
        except RuntimeError as error:
            line = CheckResult("empiroar meta", Status.FAIL, str(error))
            tally[line.status] += 1
            print(line.line() + "\n")
            continue
        t1 = tier1.compare(fx, case, output)
        t1_results.append(t1)
        lines = [
            result_line(f"tier 1: {t1.written} rows vs 50-digit reference", t1.failures)
        ]
        if plink is None:
            t2_results[name] = "no PLINK"
            lines.append(
                CheckResult(
                    "tier 2: PLINK 1.9 print-exact", Status.SKIPPED, plink_detail
                )
            )
        else:
            t2 = tier2.compare(fx, case, output, plink, workdir)
            t2_results[name] = t2
            lines.append(
                result_line(
                    f"tier 2: {t2.compared} rows vs PLINK 1.9 print-exact", t2.failures
                )
            )
        for line in lines:
            tally[line.status] += 1
            print(line.line())
        print()

    if t1_results:
        print("## Summary\n")
        print(summary.summary(t1_results, t2_results) + "\n")
        print("## Tier 1 columns\n")
        print(summary.tier1_detail(t1_results) + "\n")
        if any(isinstance(r, tier2.Tier2Result) for r in t2_results.values()):
            print("## Tier 2 fields\n")
            print(summary.tier2_detail(t2_results) + "\n")
    code = report(tally, allow_all_skipped=False)
    if code == 0 and tally[Status.SKIPPED] and not args.allow_skip:
        print(
            "\nTier 2 was skipped: PLINK 1.9 is not on PATH. Install it (see README.md), "
            "point --plink / PLINK_BIN at it, or pass --allow-skip if that is expected here."
        )
        return 2
    return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.TimeoutExpired as error:
        raise SystemExit(f"a tool did not finish in time: {error}") from error

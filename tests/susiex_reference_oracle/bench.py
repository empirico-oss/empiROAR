#!/usr/bin/env python3
"""Wall time and peak memory of `finemap-susiex` against the SuSiEx binary.

One region of `p` variants over `K` ancestries, for each `p` in `--sizes` and
`K` in `--ancestries`. The two sides do different amounts of work, and the
table says so: the port's time covers reading the GWAS tree, computing each
ancestry's panel LD from genotypes, and the fit; SuSiEx's covers reading the
port's exported precomputed LD and the fit. Peak RSS is per process, from
`wait4`.

    python tests/susiex_reference_oracle/bench.py --empiroar target/release/empiroar
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

from susiex_oracle.cases import AFR, EAS, EUR, Params  # noqa: E402
from susiex_oracle.cohort import CohortSpec, Locus, Population, write_cohort  # noqa: E402
from susiex_oracle.port import convert_and_gwas, finemap  # noqa: E402
from susiex_oracle.reference import locate_or_build  # noqa: E402

SAS = Population("SAS", 1000, switch_rate=0.04)
AMR = Population("AMR", 1000, switch_rate=0.06)
POPULATIONS = (EUR, AFR, EAS, SAS, AMR)

#: ru_maxrss is bytes on macOS and KiB on Linux.
RSS_SCALE = 1 if platform.system() == "Darwin" else 1024


def measure(command: list[str], cwd: str | None = None) -> tuple[float, int]:
    """(wall seconds, peak RSS bytes) of one child process."""
    start = time.perf_counter()
    proc = subprocess.Popen(
        command, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    _, status, usage = os.wait4(proc.pid, 0)
    wall = time.perf_counter() - start
    stderr = proc.stderr.read().decode() if proc.stderr else ""
    if os.waitstatus_to_exitcode(status) != 0:
        raise RuntimeError(f"{command[0]} failed: {stderr.strip()[-300:]}")
    return wall, usage.ru_maxrss * RSS_SCALE


def port_command(binary, cohort, roar, gwas, out, region, threads) -> list[str]:
    command = [
        binary, "--threads", str(threads),
        "experimental", "finemap-susiex",
        "--gwas-output", gwas, "--phenotype", "quant", "--genetic-data", roar,
        "--output", out, "--region", region, "--write-mode", "overwrite",
        *Params().port_flags(),
    ]  # fmt: skip
    for name, path in cohort.sample_files.items():
        command += ["--sample-set", f"{name}={path}"]
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--empiroar", required=True)
    parser.add_argument("--sizes", default="2000,5000,10000")
    parser.add_argument("--ancestries", default="2,3,5")
    parser.add_argument("--samples", type=int, default=1000, help="per ancestry")
    parser.add_argument("--work")
    parser.add_argument("--skip-reference", action="store_true")
    parser.add_argument("--json", help="also write the rows here")
    args = parser.parse_args()

    work = args.work or tempfile.mkdtemp(prefix="susiex-bench-")
    susiex = (
        None
        if args.skip_reference
        else locate_or_build(os.path.join(work, "susiex-build"))
    )
    threads = os.cpu_count() or 1
    rows = []
    print(
        "| p | K | port wall s (1 thread) | port wall s "
        f"({threads} threads) | port peak RSS MiB | SuSiEx wall s | SuSiEx peak RSS MiB "
        "| L | iterations |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for k in (int(v) for v in args.ancestries.split(",")):
        for p in (int(v) for v in args.sizes.split(",")):
            pops = tuple(
                Population(pop.name, args.samples, pop.switch_rate)
                for pop in POPULATIONS[:k]
            )
            locus = Locus(
                1_000_000, p, spacing=100, causal=(p // 4, p // 2, 3 * p // 4)
            )
            spec = CohortSpec(pops, (locus,), seed=p + k, tags_per_causal=3)
            case = os.path.join(work, f"p{p}_k{k}")
            shutil.rmtree(case, ignore_errors=True)
            cohort = write_cohort(spec, case)
            roar, gwas = convert_and_gwas(args.empiroar, cohort, case)

            out = os.path.join(case, "fm")
            one_wall, _ = measure(
                port_command(args.empiroar, cohort, roar, gwas, out, locus.region, 1)
            )
            wall, rss = measure(
                port_command(
                    args.empiroar, cohort, roar, gwas, out, locus.region, threads
                )
            )
            row = {
                "p": p,
                "k": k,
                "port_wall_1t": one_wall,
                "port_wall": wall,
                "port_rss": rss,
            }

            if susiex:
                run = finemap(
                    args.empiroar, cohort, roar, gwas, os.path.join(case, "export_run"),
                    "quant", [locus.region], Params().port_flags(),
                )  # fmt: skip
                report = run.regions[locus.region]
                row["n_sig"], row["iterations"] = report["n_sig"], report["iterations"]
                region_dir = run.region_dir(locus.region)
                with open(os.path.join(region_dir, "manifest.json")) as fh:
                    manifest = json.load(fh)
                command = [susiex]
                for flag, value in {
                    **manifest["susiex_args"],
                    **Params().reference_flags(),
                }.items():
                    command += [flag, str(value)]
                command += [
                    "--out_dir",
                    ".",
                    "--out_name",
                    "bench",
                    "--plink",
                    "unused",
                    "--threads",
                    "1",
                ]
                row["susiex_wall"], row["susiex_rss"] = measure(command, cwd=region_dir)
                shutil.rmtree(os.path.join(case, "export_run"), ignore_errors=True)

            rows.append(row)
            mib = lambda b: f"{b / 2**20:.0f}"  # noqa: E731
            print(
                f"| {p} | {k} | {one_wall:.2f} | {wall:.2f} | {mib(rss)} | "
                + (
                    f"{row['susiex_wall']:.2f} | {mib(row['susiex_rss'])} | "
                    f"{row['n_sig']} | {row['iterations']} |"
                    if susiex
                    else "- | - | - | - |"
                ),
                flush=True,
            )
            shutil.rmtree(case, ignore_errors=True)

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(
                {"host": platform.platform(), "threads": threads, "rows": rows},
                fh,
                indent=2,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())

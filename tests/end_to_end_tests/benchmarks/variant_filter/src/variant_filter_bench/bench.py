"""Driver: generate fixture -> convert -> variant-filter thread sweep -> report.

Runs the real ``empiroar`` binary through ``subprocess`` (per repo test
conventions) and measures wall time and CPU utilisation for each thread count,
so the decode-ahead pipeline's scaling can be compared against a single-thread
baseline.
"""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from variant_filter_bench.plink_fixture import PlinkFixtureSpec, write_plink_fixture

# Default binary: build once with just the two subcommands this benchmark needs
# (no MKL/BLAS), then pass its path via --empiroar-bin to avoid cargo overhead.
_DEFAULT_BIN = "cargo run -p empiroar-cli --no-default-features --features convert,variant-filter --release --"


@dataclass
class RunResult:
    threads: int
    wall_seconds: float
    variants_in: int
    variants_out: int
    cpu_mean_pct: float | None
    cpu_max_pct: float | None

    @property
    def variants_per_second(self) -> float:
        return self.variants_in / self.wall_seconds if self.wall_seconds > 0 else 0.0


def _run(cmd: list[str], log_path: Path) -> None:
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
    if proc.returncode != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8").splitlines()[-40:])
        raise SystemExit(
            f"command failed ({proc.returncode}): {' '.join(shlex.quote(c) for c in cmd)}\n"
            f"--- tail of {log_path} ---\n{tail}"
        )


def _read_metadata(roar_dir: Path) -> dict:
    return json.loads((roar_dir / "metadata.json").read_text(encoding="utf-8"))


def _convert(bin_argv: list[str], prefix: Path, out_roar: Path, work: Path) -> int:
    cmd = [
        *bin_argv,
        "convert",
        "--from",
        "plink",
        "--bed",
        str(prefix.with_suffix(".bed")),
        "--bim",
        str(prefix.with_suffix(".bim")),
        "--fam",
        str(prefix.with_suffix(".fam")),
        "--output",
        str(out_roar),
        "--write-mode",
        "overwrite",
        "--description",
        "variant-filter benchmark input",
    ]
    _run(cmd, work / "convert.log")
    return int(_read_metadata(out_roar)["total_entity_count"])


def _filter_once(
    bin_argv: list[str],
    input_roar: Path,
    out_roar: Path,
    threads: int,
    min_maf: float,
    max_missing: float,
    min_hwe: float | None,
    rows_per_batch: int,
    batches_per_file: int,
    work: Path,
) -> RunResult:
    cmd = [
        *bin_argv,
        "--threads",
        str(threads),
        "variant-filter",
        "--input",
        str(input_roar),
        "--output",
        str(out_roar),
        "--min-maf",
        str(min_maf),
        "--max-missing",
        str(max_missing),
        "--rows-per-batch",
        str(rows_per_batch),
        "--batches-per-file",
        str(batches_per_file),
        "--write-mode",
        "overwrite",
        "--resource-profile",
        "--resource-profile-interval",
        "0.5",
        "--description",
        f"variant-filter benchmark threads={threads}",
    ]
    if min_hwe is not None:
        cmd += ["--min-hwe", str(min_hwe)]

    start = time.perf_counter()
    _run(cmd, work / f"filter_t{threads}.log")
    wall = time.perf_counter() - start

    meta = _read_metadata(out_roar)
    variants_out = int(meta.get("total_entity_count", 0))
    profile = meta.get("resource_profile") or {}
    variants_in = int(
        meta.get("filter_provenance", {})
        .get("variant_filter_stats", {})
        .get("total_input", 0)
    )
    return RunResult(
        threads=threads,
        wall_seconds=wall,
        variants_in=variants_in,
        variants_out=variants_out,
        cpu_mean_pct=profile.get("cpu_mean_pct"),
        cpu_max_pct=profile.get("cpu_max_pct"),
    )


def _format_report(results: list[RunResult]) -> str:
    lines = [
        "",
        "variant-filter throughput",
        "=" * 72,
        f"{'threads':>7}  {'wall_s':>9}  {'variants/s':>12}  {'speedup':>8}  {'cpu_mean%':>9}  {'cpu_max%':>8}",
        "-" * 72,
    ]
    baseline = next((r.wall_seconds for r in results if r.threads == 1), None)
    if baseline is None and results:
        baseline = max(r.wall_seconds for r in results)
    for r in results:
        speedup = (baseline / r.wall_seconds) if (baseline and r.wall_seconds) else 0.0
        cpu_mean = f"{r.cpu_mean_pct:.1f}" if r.cpu_mean_pct is not None else "n/a"
        cpu_max = f"{r.cpu_max_pct:.1f}" if r.cpu_max_pct is not None else "n/a"
        lines.append(
            f"{r.threads:>7}  {r.wall_seconds:>9.2f}  {r.variants_per_second:>12,.0f}  "
            f"{speedup:>7.2f}x  {cpu_mean:>9}  {cpu_max:>8}"
        )
    lines.append("=" * 72)
    if results:
        out = results[0].variants_out
        inp = results[0].variants_in
        lines.append(f"variants: {inp:,} in -> {out:,} out ({(inp - out):,} rejected)")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir", type=Path, default=Path("/tmp/empiroar/variant_filter_bench")
    )
    parser.add_argument("--n-variants", type=int, default=200_000)
    parser.add_argument("--n-samples", type=int, default=2_000)
    parser.add_argument("--rare-fraction", type=float, default=0.81)
    parser.add_argument("--min-maf", type=float, default=0.01)
    parser.add_argument("--max-missing", type=float, default=0.05)
    parser.add_argument("--min-hwe", type=float, default=None)
    parser.add_argument("--missing-rate", type=float, default=0.005)
    parser.add_argument("--n-chromosomes", type=int, default=22)
    parser.add_argument("--rows-per-batch", type=int, default=1000)
    parser.add_argument("--batches-per-file", type=int, default=10)
    parser.add_argument(
        "--threads",
        type=str,
        default="1,4,8",
        help="Comma-separated thread counts to sweep (e.g. 1,4,8,16).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--empiroar-bin",
        type=str,
        default=_DEFAULT_BIN,
        help="Path to the empiroar binary, or a full command (split on spaces).",
    )
    parser.add_argument(
        "--keep-work", action="store_true", help="Do not delete the work dir first."
    )
    args = parser.parse_args(argv)

    work = args.work_dir
    if work.exists() and not args.keep_work:
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    bin_argv = shlex.split(args.empiroar_bin)
    thread_counts = [int(t) for t in args.threads.split(",") if t.strip()]

    spec = PlinkFixtureSpec(
        n_variants=args.n_variants,
        n_samples=args.n_samples,
        rare_fraction=args.rare_fraction,
        min_maf=args.min_maf,
        missing_rate=args.missing_rate,
        n_chromosomes=args.n_chromosomes,
        seed=args.seed,
    )
    print(f"generating synthetic PLINK fixture: {spec}", file=sys.stderr)
    fixture_prefix = work / "fixture"
    summary = write_plink_fixture(spec, fixture_prefix)
    print(f"  {summary}", file=sys.stderr)

    input_roar = work / "input.roar"
    print("converting PLINK -> roar ...", file=sys.stderr)
    variants_in = _convert(bin_argv, fixture_prefix, input_roar, work)
    print(f"  input variants: {variants_in:,}", file=sys.stderr)

    results: list[RunResult] = []
    for threads in thread_counts:
        out_roar = work / f"filtered_t{threads}.roar"
        print(f"running variant-filter (threads={threads}) ...", file=sys.stderr)
        result = _filter_once(
            bin_argv,
            input_roar,
            out_roar,
            threads,
            args.min_maf,
            args.max_missing,
            args.min_hwe,
            args.rows_per_batch,
            args.batches_per_file,
            work,
        )
        # Fallback if provenance stats were unavailable (no QC filter recorded).
        if result.variants_in == 0:
            result.variants_in = variants_in
        results.append(result)
        print(
            f"  threads={threads} wall={result.wall_seconds:.2f}s "
            f"throughput={result.variants_per_second:,.0f} variants/s",
            file=sys.stderr,
        )

    report = _format_report(results)
    print(report)
    (work / "report.txt").write_text(report, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

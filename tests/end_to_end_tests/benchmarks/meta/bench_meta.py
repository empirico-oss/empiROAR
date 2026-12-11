#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "numpy", "pyarrow"]
# ///
"""Wall time and peak RSS of ``empiroar meta``, a baseline binary against a new one.

Synthesizes one quantitative-trait GWAS results tree (cached under
``--workdir``), runs ``empiroar meta`` for ``IVW_FE`` and ``IVW_RE_DL`` with
both binaries in ABBA-ordered pairs after one warmup each, reports the median
paired wall-time delta with its min..max range, checks that the two binaries
wrote the same rows, and prints markdown tables. See README.md.

Exit codes: 0 measured and verified (a delta may still be "not resolved");
1 the outputs disagree beyond what the method allows, or a run failed;
2 an arm was too noisy to support a claim.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[3]
sys.path.insert(0, str(REPO_ROOT / "tests" / "meta_reference_oracle"))

from meta_oracle.cases import MetaCase  # noqa: E402
from meta_oracle.gwas_tree import (  # noqa: E402
    PHYSICAL_SCHEMA,
    RunSummary,
    check_physical_schema,
    leaf_dir,
    write_sidecar,
)

PHENOTYPE = "bench_qt"
METHODS = ("IVW_FE", "IVW_RE_DL")
F32_COLUMNS = ("meta_beta", "meta_se", "meta_z")
EFFECT_COLUMNS = (*F32_COLUMNS, "meta_p_value")
HETEROGENEITY_COLUMNS = ("meta_q", "meta_i2")
EXACT_COLUMNS = ("n_studies", "direction", "cohorts_included")
SPEC_FILE = "bench_spec.json"
SIGN_TEST_ALPHA = 0.05


@dataclass(frozen=True)
class TreeSpec:
    n_variants: int
    n_cohorts: int
    n_chroms: int
    seed: int
    # Variants whose first cohort's SE is 1e2..1e4 times smaller than the
    # others' (weights 1e4..1e8 apart): where the DerSimonian-Laird c of the
    # two binaries may differ.
    dominant_fraction: float
    missing_fraction: float

    @property
    def cohorts(self) -> tuple[str, ...]:
        return tuple(f"COHORT{i:02d}" for i in range(self.n_cohorts))

    @property
    def chroms(self) -> tuple[str, ...]:
        return tuple(str(c + 1) for c in range(self.n_chroms))


def erfc_two_sided(z: np.ndarray) -> np.ndarray:
    erfc = np.frompyfunc(math.erfc, 1, 1)
    return erfc(np.abs(z) / math.sqrt(2.0)).astype(np.float64)


def cohort_table(
    ids: pa.Array, positions: np.ndarray, beta: np.ndarray, se: np.ndarray, n: int
) -> pa.Table:
    rows = len(beta)
    rng = np.random.default_rng(rows + n)
    alt = rng.integers(40, n, size=rows, dtype=np.uint32)
    z = beta.astype(np.float64) / se.astype(np.float64)
    p = erfc_two_sided(z)
    columns = {
        "genetic_entity_id": ids,
        "position": pa.array(positions, pa.uint32()),
        "effect_allele": pa.array(["G"] * rows, pa.string()),
        "other_allele": pa.array(["A"] * rows, pa.string()),
        "p_value": pa.array(p),
        "chi_square": pa.array(z * z),
        "neg_log10_p_value": pa.array(-np.log10(np.maximum(p, 1e-308))),
        "standard_error": pa.array(se, pa.float32()),
        "regression_type": pa.array(["LinearRegression"] * rows, pa.string()),
        "n_samples": pa.array(np.full(rows, n, np.uint32)),
        "n_alt_alleles": pa.array(alt),
        "n_ref_alleles": pa.array((2 * n - alt).astype(np.uint32)),
        "aaf": pa.array((alt / (2.0 * n)).astype(np.float32)),
        "beta": pa.array(beta, pa.float32()),
    }
    zeros = pa.array(np.zeros(rows, np.uint32))
    arrays = []
    for field in PHYSICAL_SCHEMA:
        if field.name in columns:
            arrays.append(columns[field.name])
        elif not field.nullable:
            arrays.append(zeros)
        else:
            arrays.append(pa.nulls(rows, field.type))
    return pa.Table.from_arrays(arrays, schema=PHYSICAL_SCHEMA)


def synthesize(root: Path, spec: TreeSpec) -> list[str]:
    """Write the tree under ``root``; returns the planted dominant-weight ids."""
    check_physical_schema()
    shutil.rmtree(root, ignore_errors=True)
    rng = np.random.default_rng(spec.seed)
    per_chrom = spec.n_variants // spec.n_chroms
    planted: list[str] = []
    total_rows = 0
    for chrom in spec.chroms:
        positions = np.arange(1, per_chrom + 1, dtype=np.uint32) * 100
        ids = np.array([f"{chrom}:{p}:A:G" for p in positions.tolist()], dtype=object)
        mu = rng.normal(0.0, 0.02, per_chrom)
        se = np.exp(
            rng.uniform(math.log(0.005), math.log(0.1), (spec.n_cohorts, per_chrom))
        )
        dominant = rng.random(per_chrom) < spec.dominant_fraction
        se[0, dominant] *= 10.0 ** -rng.uniform(2.0, 4.0, int(dominant.sum()))
        beta = mu + rng.normal(0.0, 1.5, se.shape) * se
        present = rng.random(se.shape) >= spec.missing_fraction
        present[0, dominant] = True
        planted += ids[dominant].tolist()
        for c, cohort in enumerate(spec.cohorts):
            keep = present[c]
            table = cohort_table(
                pa.array(ids[keep], pa.string()),
                positions[keep],
                beta[c, keep].astype(np.float32),
                se[c, keep].astype(np.float32),
                1000 + 250 * c,
            )
            leaf = leaf_dir(root, cohort, PHENOTYPE, chrom)
            leaf.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, leaf / "data.parquet", compression="zstd")
            total_rows += table.num_rows
    write_sidecar(
        root,
        "bench-qt",
        RunSummary(
            trait="qt",
            cohorts=spec.cohorts,
            phenotypes=(PHENOTYPE,),
            chromosomes=spec.chroms,
            total_rows=total_rows,
            n_variants=per_chrom * spec.n_chroms,
            n_files=spec.n_cohorts * spec.n_chroms,
        ),
    )
    return planted


def ensure_tree(workdir: Path, spec: TreeSpec) -> tuple[Path, set[str]]:
    """The tree for ``spec``, synthesized only when the cached one differs."""
    root = workdir / "gwas"
    marker = workdir / SPEC_FILE
    if marker.exists():
        cached = json.loads(marker.read_text())
        if cached["spec"] == asdict(spec) and root.is_dir():
            print(f"GWAS tree: reusing {root}")
            return root, set(cached["planted"])
    print(f"GWAS tree: synthesizing {spec} under {root}")
    started = time.perf_counter()
    planted = synthesize(root, spec)
    marker.write_text(json.dumps({"spec": asdict(spec), "planted": planted}))
    print(f"GWAS tree: written in {time.perf_counter() - started:.1f} s")
    return root, set(planted)


@dataclass(frozen=True)
class Sample:
    wall_s: float
    peak_rss_kib: int


def run_meta(binary: str, gwas: Path, method: str, out: Path) -> Sample:
    """One ``empiroar meta`` run into a fresh ``out``. Peak RSS comes from
    ``wait4`` on this child alone, not from cumulative ``RUSAGE_CHILDREN``."""
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    command = [
        binary,
        "meta",
        "--gwas-output",
        str(gwas),
        "--output",
        str(out / "meta"),
        "--working-dir",
        str(out / "staging"),
        "--run-id",
        "bench",
        "--no-log",
        *MetaCase("bench", method).flags(),
    ]
    with open(out / "stderr.txt", "wb") as stderr:
        started = time.perf_counter()
        proc = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=stderr)
        _, status, rusage = os.wait4(proc.pid, 0)
        wall = time.perf_counter() - started
    proc.returncode = os.waitstatus_to_exitcode(status)
    if proc.returncode != 0:
        tail = (out / "stderr.txt").read_text(errors="replace").splitlines()[-5:]
        raise RuntimeError(
            f"{' '.join(command)} exited {proc.returncode}:\n" + "\n".join(tail)
        )
    # ru_maxrss is KiB on Linux and bytes on macOS.
    rss = rusage.ru_maxrss // 1024 if sys.platform == "darwin" else rusage.ru_maxrss
    return Sample(wall, rss)


def read_rows(meta_dir: Path) -> pa.Table:
    columns = ["genetic_entity_id", *EFFECT_COLUMNS, *HETEROGENEITY_COLUMNS]
    columns += list(EXACT_COLUMNS)
    tables = []
    for path in sorted(meta_dir.glob("phenotype_id=*/chrom=*/*.parquet")):
        table = pq.read_table(path, columns=columns)
        chrom = path.parent.name.split("=", 1)[1]
        tables.append(table.append_column("chrom", pa.array([chrom] * len(table))))
    table = pa.concat_tables(tables)
    order = pc.sort_indices(
        table, [("chrom", "ascending"), ("genetic_entity_id", "ascending")]
    )
    return table.take(order)


def bits(column: pa.ChunkedArray) -> np.ndarray:
    values = column.to_numpy()
    return values.view(np.uint32 if values.dtype == np.float32 else np.uint64)


@dataclass
class Comparison:
    rows: tuple[int, int]
    failures: list[str]
    differing: int = 0
    differing_f32: int = 0
    differing_f32_unplanted: int = 0
    max_rel: float = 0.0


def compare(
    method: str, base: pa.Table, new: pa.Table, planted: set[str]
) -> Comparison:
    """``IVW_FE`` must be bit-identical. ``IVW_RE_DL`` may differ in the effect
    columns (the DerSimonian-Laird c changed); heterogeneity, n_studies,
    direction and the contributing cohorts must not."""
    out = Comparison(rows=(base.num_rows, new.num_rows), failures=[])
    if base.num_rows != new.num_rows:
        out.failures.append(f"{method}: {base.num_rows} rows vs {new.num_rows}")
        return out
    if base["genetic_entity_id"] != new["genetic_entity_id"]:
        out.failures.append(f"{method}: the written variant sets differ")
        return out
    for name in EXACT_COLUMNS:
        if base[name] != new[name]:
            out.failures.append(f"{method}: {name} differs")
    for name in HETEROGENEITY_COLUMNS:
        n = int(np.count_nonzero(bits(base[name]) != bits(new[name])))
        if n:
            out.failures.append(f"{method}: {name} differs on {n} rows")
    effect = np.zeros(base.num_rows, bool)
    f32 = np.zeros(base.num_rows, bool)
    for name in EFFECT_COLUMNS:
        differs = bits(base[name]) != bits(new[name])
        effect |= differs
        if name in F32_COLUMNS:
            f32 |= differs
        if differs.any():
            a = base[name].to_numpy().astype(np.float64)[differs]
            b = new[name].to_numpy().astype(np.float64)[differs]
            rel = np.abs(a - b) / np.maximum(np.abs(a), np.finfo(np.float64).tiny)
            out.max_rel = max(out.max_rel, float(rel.max()))
    out.differing = int(effect.sum())
    out.differing_f32 = int(f32.sum())
    ids = base["genetic_entity_id"].to_numpy(zero_copy_only=False)[f32]
    out.differing_f32_unplanted = sum(1 for i in ids if i not in planted)
    if method == "IVW_FE" and out.differing:
        out.failures.append(f"IVW_FE: {out.differing} rows differ in effect columns")
    return out


@dataclass(frozen=True)
class Arm:
    samples: list[Sample]

    @property
    def walls(self) -> list[float]:
        return [s.wall_s for s in self.samples]

    @property
    def median_wall(self) -> float:
        return statistics.median(self.walls)

    @property
    def spread(self) -> float:
        """``(max - min) / median`` of the wall times."""
        return (max(self.walls) - min(self.walls)) / self.median_wall

    @property
    def median_rss_mib(self) -> float:
        return statistics.median(s.peak_rss_kib for s in self.samples) / 1024


@dataclass(frozen=True)
class Paired:
    """``(new - baseline) / baseline`` wall time of each iteration's pair.

    Resolved only when every paired delta has the same sign: under no effect
    each sign is a coin flip, so that happens with probability ``2^(1 - n)``
    (two-sided sign test), and ``min..max`` is the interval reported. Below
    six pairs that probability exceeds ``SIGN_TEST_ALPHA`` even when the signs
    agree, so no direction is claimed."""

    deltas: list[float]

    @property
    def median(self) -> float:
        return statistics.median(self.deltas)

    @property
    def sign_test_p(self) -> float:
        return 2.0 ** (1 - len(self.deltas))

    @property
    def verdict(self) -> str:
        if self.sign_test_p > SIGN_TEST_ALPHA:
            return "not resolved (too few pairs)"
        if min(self.deltas) > 0:
            return "new slower"
        if max(self.deltas) < 0:
            return "new faster"
        return "not resolved"


def pct(x: float) -> str:
    return f"{100.0 * x:+.1f}%"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="baseline empiroar binary")
    parser.add_argument("--new", required=True, help="new empiroar binary")
    parser.add_argument("--workdir", default="/tmp/empiroar/meta_bench")
    parser.add_argument("--runs", type=int, default=7, help="timed pairs per method")
    parser.add_argument("--n-variants", type=int, default=1_000_000)
    parser.add_argument("--n-cohorts", type=int, default=10)
    parser.add_argument("--n-chroms", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261016)
    parser.add_argument("--dominant-fraction", type=float, default=0.01)
    parser.add_argument("--missing-fraction", type=float, default=0.1)
    parser.add_argument(
        "--max-spread",
        type=float,
        default=0.10,
        help="(max - min) / median above which an arm is inconclusive",
    )
    parser.add_argument("--method", action="append", choices=METHODS)
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    if args.runs < 2:
        parser.error("--runs must be at least 2")

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    spec = TreeSpec(
        n_variants=args.n_variants,
        n_cohorts=args.n_cohorts,
        n_chroms=args.n_chroms,
        seed=args.seed,
        dominant_fraction=args.dominant_fraction,
        missing_fraction=args.missing_fraction,
    )
    gwas, planted = ensure_tree(workdir, spec)
    binaries = {"baseline": args.baseline, "new": args.new}
    print(f"baseline: {args.baseline}\nnew:      {args.new}")
    print(
        f"host: {platform.node()}, {os.cpu_count()} CPUs, "
        f"load average at start {' '.join(f'{x:.2f}' for x in os.getloadavg())}"
    )

    failed = False
    noisy = False
    summary = []
    deltas = []
    for method in args.method or METHODS:
        arms: dict[str, list[Sample]] = {name: [] for name in binaries}
        out = {name: workdir / "runs" / method / name for name in binaries}
        for name, binary in binaries.items():
            run_meta(binary, gwas, method, out[name])
        for i in range(args.runs):
            # ABBA: a drift within the invocation does not favour either arm.
            order = list(binaries) if i % 2 == 0 else list(reversed(binaries))
            for name in order:
                sample = run_meta(binaries[name], gwas, method, out[name])
                arms[name].append(sample)
                print(
                    f"  {method} pair {i + 1} {name}: {sample.wall_s:.3f} s, "
                    f"peak RSS {sample.peak_rss_kib / 1024:.0f} MiB"
                )
        base, new = Arm(arms["baseline"]), Arm(arms["new"])
        paired = Paired(
            [(n - b) / b for b, n in zip(base.walls, new.walls, strict=True)]
        )
        for name, arm in (("baseline", base), ("new", new)):
            summary.append(
                f"| {method} | {name} | {len(arm.samples)} | {arm.median_wall:.3f} | "
                f"{min(arm.walls):.3f} | {max(arm.walls):.3f} | "
                f"{100 * arm.spread:.1f}% | {arm.median_rss_mib:.0f} |"
            )
        if max(base.spread, new.spread) > args.max_spread:
            noisy = True
            verdict = f"inconclusive (spread above {100 * args.max_spread:.0f}%)"
        else:
            verdict = f"{paired.verdict} (sign test p = {paired.sign_test_p:.3f})"
        cmp = compare(
            method,
            read_rows(out["baseline"] / "meta"),
            read_rows(out["new"] / "meta"),
            planted,
        )
        failed |= bool(cmp.failures)
        rss = (new.median_rss_mib - base.median_rss_mib) / base.median_rss_mib
        deltas.append(
            f"| {method} | {pct(paired.median)} | {pct(min(paired.deltas))} .. "
            f"{pct(max(paired.deltas))} | {pct(rss)} | {verdict} | "
            f"{cmp.rows[0]} / {cmp.rows[1]} | {cmp.differing} | {cmp.differing_f32} "
            f"({cmp.differing_f32_unplanted} unplanted) | {cmp.max_rel:.2e} | "
            f"{'FAIL: ' + '; '.join(cmp.failures) if cmp.failures else 'ok'} |"
        )

    print(f"load average at end {' '.join(f'{x:.2f}' for x in os.getloadavg())}")
    print(
        "\n| method | arm | runs | median wall (s) | min wall (s) | max wall (s) "
        "| spread (max-min)/median | median peak RSS (MiB) |"
    )
    print("|---|---|---|---|---|---|---|---|")
    print("\n".join(summary))
    print(
        "\n| method | median paired wall delta | paired delta min .. max "
        "| median peak RSS delta | timing | rows (base / new) | rows differing "
        "| f32 columns differing | max rel diff | output check |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    print("\n".join(deltas))
    print(
        f"\n{len(planted)} variants planted with a dominant cohort (weights 1e4..1e8 apart)."
    )
    if failed:
        return 1
    return 2 if noisy else 0


if __name__ == "__main__":
    sys.exit(main())

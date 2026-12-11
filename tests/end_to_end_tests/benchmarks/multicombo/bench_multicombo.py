#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pyarrow"]
# ///
"""Peak memory and wall time of ``empiroar experimental multicombo``.

Synthesizes one PLINK cohort (cached under ``--workdir``), converts it to
ROAR with the binary under test, then runs workloads that each isolate one
cost: the one-pass CallTable over many common variants, the read and decode
of the referenced rows, one many-condition combo, and a realistic many-combo
set. Peak RSS is the child's ``ru_maxrss`` from ``os.wait4``. See README.md.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

SPEC_FILE = "bench_spec.json"
# PLINK .bed codes for (A1 count) 0, 1, 2 and missing; A1 is ALT on convert.
_BED_CODE = np.array([0b11, 0b10, 0b00, 0b01], dtype=np.uint8)
_MIB = 1024**2


@dataclass(frozen=True)
class CohortSpec:
    n_samples: int
    n_common: int
    n_rare: int
    missing_rate: float
    seed: int


@dataclass
class Measurement:
    workload: str
    n_variants: int
    wall_s: list[float]
    peak_rss_mib: list[float]

    def row(self) -> str:
        wall = statistics.median(self.wall_s)
        rss = statistics.median(self.peak_rss_mib)
        return (
            f"| {self.workload} | {self.n_variants} | {wall:.3f} | "
            f"{min(self.wall_s):.3f} | {max(self.wall_s):.3f} | {rss:.0f} |"
        )


def referenced_ids(combos: list[str]) -> list[str]:
    """Distinct variants a workload references, in first-seen order."""
    seen: dict[str, None] = {}
    for line in combos:
        for condition in json.loads(line)["conditions"]:
            for term in condition["variant_calls"]:
                seen.setdefault(term["variant"], None)
    return list(seen)


def _write_plink(spec: CohortSpec, prefix: Path) -> None:
    """chr1 holds the common variants (MAF 0.2-0.4), chr2 the rare ones."""
    rng = np.random.default_rng(spec.seed)
    n = spec.n_samples
    bytes_per_variant = (n + 3) // 4
    with open(f"{prefix}.bed", "wb") as bed, open(f"{prefix}.bim", "w") as bim:
        bed.write(bytes([0x6C, 0x1B, 0x01]))
        for chrom, count, low, high in (
            ("chr1", spec.n_common, 0.2, 0.4),
            ("chr2", spec.n_rare, 0.0005, 0.005),
        ):
            for start in range(0, count, 500):
                block = min(500, count - start)
                maf = rng.uniform(low, high, size=(block, 1))
                calls = rng.binomial(2, maf, size=(block, n)).astype(np.uint8)
                calls[rng.random((block, n)) < spec.missing_rate] = 3
                codes = _BED_CODE[calls]
                padded = np.zeros((block, bytes_per_variant * 4), dtype=np.uint8)
                padded[:, :n] = codes
                quads = padded.reshape(block, bytes_per_variant, 4)
                packed = (
                    quads[:, :, 0]
                    | (quads[:, :, 1] << 2)
                    | (quads[:, :, 2] << 4)
                    | (quads[:, :, 3] << 6)
                )
                bed.write(packed.astype(np.uint8).tobytes())
                for i in range(start, start + block):
                    pos = 100 + i * 10
                    bim.write(f"{chrom}\t{chrom}:{pos}:G:A\t0\t{pos}\tA\tG\n")
    with open(f"{prefix}.fam", "w") as fam:
        fam.writelines(f"s{i}\ts{i}\t0\t0\t0\t-9\n" for i in range(n))


def cohort(binary: str, workdir: Path, spec: CohortSpec) -> Path:
    roar = workdir / "cohort.roar"
    spec_path = workdir / SPEC_FILE
    if roar.is_dir() and spec_path.is_file():
        if json.loads(spec_path.read_text()) == asdict(spec):
            return roar
    subprocess.run(["rm", "-rf", str(workdir)], check=True)
    workdir.mkdir(parents=True)
    prefix = workdir / "cohort"
    started = time.perf_counter()
    _write_plink(spec, prefix)
    print(
        f"synthesized PLINK in {time.perf_counter() - started:.1f} s", file=sys.stderr
    )
    subprocess.run(
        [
            binary,
            "convert",
            "--bed",
            f"{prefix}.bed",
            "--bim",
            f"{prefix}.bim",
            "--fam",
            f"{prefix}.fam",
            "-o",
            str(roar),
            "--quiet",
        ],
        check=True,
    )
    for suffix in (".bed", ".bim", ".fam"):
        Path(f"{prefix}{suffix}").unlink()
    spec_path.write_text(json.dumps(asdict(spec)))
    return roar


def common_id(i: int) -> str:
    return f"chr1:{100 + i * 10}:G:A"


def rare_id(i: int) -> str:
    return f"chr2:{100 + i * 10}:G:A"


def _combo(name: str, conditions: list[tuple[int, list[tuple[str, object]]]]) -> str:
    return json.dumps(
        {
            "type": "multicombo",
            "name": name,
            "default_value": 0,
            "conditions": [
                {
                    "output_value": value,
                    "variant_calls": [{"variant": v, "call": c} for v, c in terms],
                }
                for value, terms in conditions
            ],
        }
    )


def table_workload(ids: list[str], group: int) -> list[str]:
    """Reads every id; each combo ANDs ``group`` hom-alt terms, so rows are tiny."""
    return [
        _combo(f"t{k}", [(1, [(v, 2) for v in ids[k : k + group]])])
        for k in range(0, len(ids), group)
    ]


def many_condition_workload(
    pool: list[str], n_conditions: int, copies: int, seed: int
) -> list[str]:
    """``copies`` of one combo of ``n_conditions`` 2-3 term conditions over ``pool``.

    One copy evaluates in less than the run-to-run noise, so the per-combo
    cost is read from many copies on one thread.
    """
    rng = np.random.default_rng(seed)
    call_sets: list[object] = [0, 1, 2, [1, 2]]
    conditions = []
    for c in range(n_conditions):
        picks = rng.choice(len(pool), size=int(rng.integers(2, 4)), replace=False)
        terms = [(pool[p], call_sets[int(rng.integers(len(call_sets)))]) for p in picks]
        conditions.append((1 + c % 2, terms))
    return [_combo(f"many{k}", conditions) for k in range(copies)]


def realistic_workload(spec: CohortSpec, n_combos: int, seed: int) -> list[str]:
    """Carrier combos of 2-3 terms, two thirds over common and one third over rare."""
    rng = np.random.default_rng(seed)
    combos = []
    for k in range(n_combos):
        rare = k % 3 == 0
        pick = rare_id if rare else common_id
        count = spec.n_rare if rare else spec.n_common
        ids = [
            pick(int(i))
            for i in rng.choice(count, size=int(rng.integers(2, 4)), replace=False)
        ]
        combos.append(
            _combo(
                f"r{k}",
                [
                    (2, [(v, [1, 2]) for v in ids]),
                    (1, [(ids[0], [1, 2])]),
                ],
            )
        )
    return combos


def run_once(argv: list[str], out: Path) -> tuple[float, float]:
    subprocess.run(["rm", "-rf", str(out)], check=True)
    # stderr goes to a file, not a pipe: wait4 (for ru_maxrss) does not drain
    # a pipe, so a child writing more than its buffer would block forever.
    with tempfile.TemporaryFile() as stderr_file:
        started = time.perf_counter()
        process = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=stderr_file)
        _, status, usage = os.wait4(process.pid, 0)
        wall = time.perf_counter() - started
        stderr_file.seek(0)
        stderr = stderr_file.read().decode()
    if os.waitstatus_to_exitcode(status) != 0:
        raise RuntimeError(f"{' '.join(argv)} failed:\n{stderr}")
    # ru_maxrss is bytes on macOS and KiB on Linux.
    scale = 1 if platform.system() == "Darwin" else 1024
    return wall, usage.ru_maxrss * scale / _MIB


def measure(
    name: str,
    combos: list[str],
    args: argparse.Namespace,
    roar: Path,
    policy: str = "null-if-ambiguous",
    threads: int | None = None,
) -> Measurement:
    """One warmup, then ``--runs`` timed runs of one workload."""
    path = args.workdir / f"{name}.jsonl"
    path.write_text("\n".join(combos) + "\n")
    out = args.workdir / "out.roar"
    argv = [
        args.bin,
        "experimental",
        "multicombo",
        "-i",
        str(roar),
        "-c",
        str(path),
        "-o",
        str(out),
        "--missing-policy",
        policy,
        "--quiet",
        "--no-log",
    ]
    if args.block_size is not None:
        argv += ["--block-size", str(args.block_size)]
    if threads is not None:
        argv += ["--threads", str(threads)]
        name = f"{name} (1 thread)" if threads == 1 else f"{name} ({threads} threads)"
    run_once(argv, out)
    walls, peaks = [], []
    for _ in range(args.runs):
        wall, peak = run_once(argv, out)
        walls.append(wall)
        peaks.append(peak)
    return Measurement(name, len(referenced_ids(combos)), walls, peaks)


def serialized_bitmap_bytes(roar: Path, ids: set[str]) -> int:
    """Portable size of the three stored bitmaps of each id: a CallTable floor."""
    total = 0
    for part in sorted(roar.glob("chrom=*/*.parquet")):
        table = pq.read_table(part, columns=["genetic_entity_id", "genotypes"])
        for entity, blob in zip(
            table.column("genetic_entity_id").to_pylist(),
            table.column("genotypes").to_pylist(),
        ):
            if entity in ids:
                total += sum(struct.unpack_from("<3I", blob))
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--bin", required=True, help="release empiroar with experimental"
    )
    parser.add_argument("--workdir", type=Path, default=Path("/tmp/multicombo-bench"))
    parser.add_argument("--samples", type=int, default=100_000)
    parser.add_argument("--common", type=int, default=10_000)
    parser.add_argument("--rare", type=int, default=10_000)
    parser.add_argument("--combos", type=int, default=10_000)
    parser.add_argument("--conditions", type=int, default=50)
    parser.add_argument("--copies", type=int, default=100)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--block-size",
        type=int,
        default=None,
        help="pass --block-size to every run (default: the command's own)",
    )
    args = parser.parse_args()

    spec = CohortSpec(
        args.samples, args.common, args.rare, missing_rate=0.005, seed=20261123
    )
    roar = cohort(args.bin, args.workdir, spec)
    common = [common_id(i) for i in range(spec.n_common)]
    rare = [rare_id(i) for i in range(spec.n_rare)]
    pool = common[:100]

    print(
        f"machine: {platform.machine()} {platform.processor()} {os.cpu_count()} cpus; "
        f"cohort {spec}"
    )
    print(f"block size: {args.block_size or 'command default'}")
    print(
        "\n| workload | referenced variants | median wall s | min | max "
        "| median peak RSS MiB |"
    )
    print("|---|---|---|---|---|---|")
    measurements = [
        measure("startup_10_common", table_workload(common[:10], 10), args, roar)
    ]
    sizes = sorted({s for s in (1000, 5000, spec.n_common) if s <= spec.n_common})
    for size in sizes:
        measurements.append(
            measure(
                f"table_{size}_common", table_workload(common[:size], 10), args, roar
            )
        )
    for size in (sizes[0], sizes[-1]):
        measurements.append(
            measure(
                f"table_{size}_common",
                table_workload(common[:size], 10),
                args,
                roar,
                threads=1,
            )
        )
    measurements.append(
        measure(f"table_{spec.n_rare}_rare", table_workload(rare, 10), args, roar)
    )
    measurements.append(
        measure(
            "pool_100_one_condition", table_workload(pool, 100), args, roar, threads=1
        )
    )
    for policy in ("null-if-ambiguous", "default-if-any-missing"):
        measurements.append(
            measure(
                f"many_{args.conditions}_conditions_x{args.copies}_{policy}",
                many_condition_workload(pool, args.conditions, args.copies, seed=7),
                args,
                roar,
                policy,
                threads=1,
            )
        )
    realistic = realistic_workload(spec, args.combos, seed=11)
    measurements.append(
        measure(f"realistic_{args.combos}_combos", realistic, args, roar)
    )
    # The same reads with near-empty outputs: the difference is evaluation
    # plus writing the realistic rows.
    measurements.append(
        measure(
            "table_realistic_ids",
            table_workload(sorted(referenced_ids(realistic)), 10),
            args,
            roar,
        )
    )
    for m in measurements:
        print(m.row())

    print("\n| referenced variants | serialized bitmap MiB (CallTable floor) |")
    print("|---|---|")
    for label, ids in (
        (f"{spec.n_common} common", set(common)),
        (f"{spec.n_rare} rare", set(rare)),
    ):
        print(f"| {label} | {serialized_bitmap_bytes(roar, ids) / _MIB:.1f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Run phenotype-slice arms against one or more empiroar binaries; see README.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import psutil

from phenotype_slices_bench import counters, report
from phenotype_slices_bench.arms import ARM_SETS, ExternalArm, command
from phenotype_slices_bench.arms import resolve_arms, timeseries_path
from phenotype_slices_bench.fixture import Fixture, FixtureSpec
from phenotype_slices_bench.fixture import build_fixture, read_manifest
from phenotype_slices_bench.digest import sha256_file
from phenotype_slices_bench.measure import run_measured

MIN_GATE_REPEATS = 3
RECORD_FILE = "record.json"
RECORD_VERSION = 3
TUNING_ENV_NAMES = frozenset(
    "EMPIROAR_LOG_LEVEL EMPIROAR_THREADS EMPIROAR_BLAS_THREADS EMPIROAR_STORAGE_WORKERS "
    "EMPIROAR_SETTINGS_FILE EMPIROAR_SCORE_DEBUG EMPIROAR_SPA_DEBUG "
    "EMPIROAR_LD_CLUMP_PROFILE EMPIROAR_DECODE_PAGE_PROBE "
    "VECLIB_MAXIMUM_THREADS OPENBLAS_NUM_THREADS".split()
)
SETTINGS_FILE_ENV = "EMPIROAR_SETTINGS_FILE"
TUNING_ENV_PREFIXES = ("MKL_", "OMP_", "MALLOC_", "RAYON_")
BUDGET_FLAG = "--memory-budget"
BUDGET_RUN_MARKER = "budget-scheduling-v1"
CGROUP_ROOT = Path("/sys/fs/cgroup")
CGROUP_V1_MEMORY_ROOT = Path("/sys/fs/cgroup/memory")
CGROUP_UNLIMITED = 1 << 60
PROC_CGROUP = Path("/proc/self/cgroup")


def _labelled_path(value: str) -> tuple[str, Path]:
    label, sep, path = value.partition("=")
    resolved = Path(path).resolve()
    if not sep or not label or not resolved.is_file():
        raise argparse.ArgumentTypeError(f"expected LABEL=FILE, got {value!r}")
    return label, resolved


def _crates_tree(value: str) -> tuple[str, str]:
    label, sep, tree = value.partition("=")
    if not (label and sep and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", tree)):
        raise argparse.ArgumentTypeError(
            f"expected LABEL=TREE with a 40- or 64-hex git tree, got {value!r}"
        )
    return label, tree


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--binary",
        type=_labelled_path,
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="empiroar binary to measure (repeatable); the first one builds fixtures",
    )
    parser.add_argument(
        "--arms",
        default="",
        type=lambda value: [token for token in value.split(",") if token],
        help=f"comma-separated arm sets ({', '.join(ARM_SETS)}) or arm names",
    )
    parser.add_argument(
        "--external",
        type=_labelled_path,
        action="append",
        default=[],
        metavar="NAME=ARGS_FILE",
        help="real-data arm: a file of gwas dataset and test flags (repeatable)",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=FixtureSpec.seed)
    parser.add_argument(
        "--host-label",
        required=True,
        help="baseline name, e.g. dev-c4; never the nodename",
    )
    parser.add_argument(
        "--crates-tree",
        type=_crates_tree,
        action="append",
        default=[],
        metavar="LABEL=TREE",
        help="git tree hash of crates/ a binary was built from (repeatable)",
    )
    parser.add_argument(
        "--keep-output",
        action="store_true",
        help="keep each run's result tables under its run dir, for equivalence.py",
    )
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument(
        "--json", type=Path, help="results file; default under --workdir"
    )
    args = parser.parse_args(argv)
    if not args.arms and not args.external:
        parser.error("name at least one of --arms or --external")
    labels = [label for label, _ in args.binary]
    if len(set(labels)) != len(labels):
        parser.error(f"--binary labels must be distinct, got {labels}")
    tree_labels = [label for label, _ in args.crates_tree]
    if len(set(tree_labels)) != len(tree_labels):
        parser.error(f"--crates-tree labels must be distinct, got {tree_labels}")
    if not set(tree_labels) <= set(labels):
        parser.error(
            f"--crates-tree labels {tree_labels} not in --binary labels {labels}"
        )
    args.crates_tree = dict(args.crates_tree)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.repeats < MIN_GATE_REPEATS:
        print(
            f"warning: {args.repeats} repeats; a spread from fewer than "
            f"{MIN_GATE_REPEATS} cannot support a gate",
            file=sys.stderr,
        )
    args.json = (
        args.json or args.workdir / f"results-{time.strftime('%Y%m%dT%H%M%S')}.json"
    )
    if args.external:
        for flag, directory in (
            ("--workdir", args.workdir),
            ("--json", args.json.parent),
        ):
            if _inside_git_worktree(directory):
                parser.error(
                    f"{flag} {directory} is inside a git worktree; "
                    "real-data logs and results stay out of it"
                )
    args.json.parent.mkdir(parents=True, exist_ok=True)
    return args


def _inside_git_worktree(path: Path) -> bool:
    directory = path.resolve()
    while not directory.exists():
        directory = directory.parent
    probe = subprocess.run(
        ["git", "-C", str(directory), "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
    )
    return probe.stdout.strip() == "true"


DROPPED_ENV = (
    "EMPIROAR_LOG_FORMAT",
    "EMPIROAR_LOG_FILE",
)


def child_env() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key not in DROPPED_ENV}
    # The benchmark reads the debug-level gwas_test_timing lines.
    env["EMPIROAR_LOG_LEVEL"] = "DEBUG"
    env["OTEL_SDK_DISABLED"] = "true"
    return env


def measure_once(
    argv: list[str], env: dict[str, str], run_dir: Path, keep_output: bool = False
) -> dict:
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    log = run_dir / "gwas.log"
    measurement = run_measured(argv, log, env=env, milestones=counters.MILESTONES)
    timeline = {"samples": measurement.samples, "events": measurement.events}
    (run_dir / "timeline.json").write_text(json.dumps(timeline))
    log_text = log.read_text(encoding="utf-8")
    record = report.run_record(
        measurement, run_dir / "out", log_text, timeseries_path(run_dir)
    )
    if not keep_output:
        shutil.rmtree(run_dir / "out")
    shutil.rmtree(run_dir / "staging", ignore_errors=True)
    return record


def tuning_env(env: dict[str, str]) -> dict[str, str]:
    """An allowlist, so a credential such as a bearer token never reaches the results.

    A settings file is recorded and keyed by its contents' digest, not its path.
    """
    tuning = {
        k: v
        for k, v in sorted(env.items())
        if k in TUNING_ENV_NAMES or k.startswith(TUNING_ENV_PREFIXES)
    }
    if SETTINGS_FILE_ENV in tuning:
        digest = sha256_file(Path(tuning[SETTINGS_FILE_ENV]))
        tuning[SETTINGS_FILE_ENV] = f"sha256:{digest}"
    return tuning


def memory_limit_bytes(
    cgroup_root: Path = CGROUP_ROOT,
    proc_cgroup: Path = PROC_CGROUP,
    cgroup_v1_root: Path = CGROUP_V1_MEMORY_ROOT,
) -> int:
    """Physical memory, or this process's cgroup memory limit when lower: the
    tightest v2 ``memory.max`` of its cgroup and ancestors, else the tightest v1
    ``memory.limit_in_bytes``. Mirrors ``detect_usable_ram_bytes`` in
    empiroar-runtime, which ``--memory-budget auto`` shares."""
    total = psutil.virtual_memory().total
    try:
        lines = proc_cgroup.read_text().splitlines()
    except OSError:
        return total
    v2 = next(
        (p for line in lines if line.startswith("0::") and (p := line[3:].strip())), "/"
    )
    limit = _tightest_limit(cgroup_root, v2, "memory.max")
    if limit is None and (v1 := _v1_memory_path(lines)) is not None:
        limit = _tightest_limit(cgroup_v1_root, v1, "memory.limit_in_bytes")
    return total if limit is None else min(total, limit)


def _v1_memory_path(lines: list[str]) -> str | None:
    for line in lines:
        fields = line.split(":", 2)
        if len(fields) == 3 and "memory" in fields[1].split(",") and fields[2].strip():
            return fields[2].strip()
    return None


def _tightest_limit(root: Path, relative: str, file_name: str) -> int | None:
    """The lowest finite limit in ``file_name`` from ``root/relative`` up to ``root``;
    ``max``, zero and anything at or above the v1 unlimited sentinel are no limit."""
    parts = Path(relative.strip("/")).parts
    limits = []
    for depth in range(len(parts), -1, -1):
        try:
            raw = root.joinpath(*parts[:depth], file_name).read_text().strip()
        except OSError:
            continue
        if raw.isascii() and raw.isdigit() and 0 < int(raw) < CGROUP_UNLIMITED:
            limits.append(int(raw))
    return min(limits, default=None)


def _budget_values(argv: list[str]) -> list[str]:
    values = [value for flag, value in zip(argv, argv[1:]) if flag == BUDGET_FLAG]
    values += [
        t.removeprefix(f"{BUDGET_FLAG}=")
        for t in argv
        if t.startswith(f"{BUDGET_FLAG}=")
    ]
    return values


def run_key(
    binary_sha256: str,
    argv: list[str],
    tuning: dict[str, str],
    version: int = RECORD_VERSION,
    memory_limit: Callable[[], int] = memory_limit_bytes,
) -> str:
    """Identity of a run: record version, binary, command and tuning env. A
    ``--memory-budget`` run, whose record gains ``scheduling``, adds a marker, and
    the memory limit when ``auto`` sizes its slices from it."""
    material: list[object] = [version, binary_sha256, argv, tuning]
    budgets = _budget_values(argv)
    if budgets:
        material.append(BUDGET_RUN_MARKER)
    if any(value.lower() == "auto" for value in budgets):
        material.append(memory_limit())
    return hashlib.sha256(json.dumps(material).encode()).hexdigest()


def recorded_run(
    key: str, run_dir: Path, measure: Callable[[], dict], reusable: bool = True
) -> dict:
    """The run's ``record.json``, measuring first unless it holds run ``key``.

    ``reusable=False`` measures regardless, for a run whose output is wanted.
    """
    path = run_dir / RECORD_FILE
    if reusable and path.exists():
        stored = json.loads(path.read_text())
        if stored["run_key"] == key:
            return stored["record"]
    record = measure()
    staging = path.with_name(path.name + ".partial")
    staging.write_text(json.dumps({"run_key": key, "record": record}, indent=2))
    staging.rename(path)
    return json.loads(path.read_text())["record"]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base = FixtureSpec(seed=args.seed)
    harness = report.harness(Path(__file__).resolve().parent)
    binaries = [
        {**report.binary(label, path), "crates_tree": args.crates_tree.get(label)}
        for label, path in args.binary
    ]
    fixtures: dict[FixtureSpec, Fixture] = {}
    plans: list[tuple[str, list[str], dict]] = []
    for arm in resolve_arms(args.arms):
        spec = arm.fixture_spec(base)
        if spec not in fixtures:
            fixtures[spec] = build_fixture(
                spec,
                args.workdir / "fixtures",
                args.binary[0][1],
                binaries[0]["sha256"],
            )
        fixture = fixtures[spec]
        dataset = {"arm": arm.description(), "fixture": read_manifest(fixture)}
        plans.append((arm.name, arm.dataset_args(fixture), dataset))
    for name, args_file in args.external:
        external = ExternalArm(name, args_file)
        plans.append((name, external.dataset_args(), external.description()))

    env = child_env()
    tuning = tuning_env(env)
    records: dict[tuple[str, str], list[dict]] = {}
    labelled = list(zip(args.binary, binaries))
    for name, dataset_args, _ in plans:
        for repeat in range(args.repeats):
            shift = repeat % len(labelled)
            for (label, empiroar), info in labelled[shift:] + labelled[:shift]:
                run_dir = args.workdir / "runs" / name / label / str(repeat)
                argv = command(empiroar, dataset_args, run_dir, args.threads)
                record = recorded_run(
                    run_key(info["sha256"], argv, tuning),
                    run_dir,
                    lambda: measure_once(argv, env, run_dir, args.keep_output),
                    reusable=not args.keep_output or (run_dir / "out").is_dir(),
                )
                records.setdefault((name, label), []).append(record)
                print(
                    f"{name} {label} #{repeat}: wall {record['wall_s']:.2f}s "
                    f"kernel peak {record['kernel_peak_mib']:.0f} MiB",
                    flush=True,
                )

    rows = report.summarize(records)
    print(report.format_table(rows))
    payload = {
        "record_version": RECORD_VERSION,
        "harness": harness,
        "host": report.host(args.host_label),
        "binaries": binaries,
        "threads": args.threads,
        "repeats": args.repeats,
        "seed": args.seed,
        "env": tuning,
        "datasets": {name: dataset for name, _, dataset in plans},
        "summary": rows,
        "runs": {f"{arm}/{label}": runs for (arm, label), runs in records.items()},
    }
    args.json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"results: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

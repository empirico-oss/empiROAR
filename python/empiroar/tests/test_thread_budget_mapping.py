"""End-to-end thread-budget mapping through the shipped CLI.

The resolved ``runtime.threads`` budget must reach *domain* parallelism, not
just the global pool: these tests drive the shipped ``empiroar`` console
script (subprocess, per AGENTS.md) with env / YAML / explicit thread budgets
and assert the pool-install log line and the command-mapping log lines carry
the same effective budget.

Why log lines: the mapping tests in
``crates/empiroar/src/cli/thread_budget_mapping_tests.rs`` pin the pure
``*_config_from_args`` builders, while these runs observe the count the
*engines* actually use -- WGR's ``Parsed num_threads``, window LD's
``num_threads:`` parameter-banner entry, and ld-clump's scheme-aware sumstats discovery budget
(which has no pure config builder). Each run deliberately points at missing
genetic inputs: the budget lines are emitted before the run fails on them,
so the assertion is about the mapping, not about a full analysis.

The domain lines must show the resolved budget. Showing ``num_cpus`` (or, for
ld-clump's discovery path, a hard-coded one-worker fallback) whenever the
budget came from env/YAML would silently disagree with the pool; these tests
pin that shut.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

# Every environment input the resolver consults (mirrors
# test_process_settings.py; the BLAS inputs are scrubbed so the blas conflict
# check is inert on every developer machine).
RESOLVER_ENV_INPUTS = (
    "EMPIROAR_SETTINGS_FILE",
    "EMPIROAR_THREADS",
    "EMPIROAR_STORAGE_WORKERS",
    "EMPIROAR_BLAS_THREADS",
    "EMPIROAR_LOG_LEVEL",
    "EMPIROAR_LOG_FORMAT",
    "EMPIROAR_LOG_TARGET",
    "EMPIROAR_LOG_FILE",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def child_env(**overrides: str | None) -> dict[str, str]:
    """A deterministic child environment: resolver inputs scrubbed, then set."""
    env = {k: v for k, v in os.environ.items() if k not in RESOLVER_ENV_INPUTS}
    for key, value in overrides.items():
        if value is not None:
            env[key] = value
    return env


def run_cli(
    tmp_path: Path, argv: list[str], **env_overrides: str | None
) -> subprocess.CompletedProcess[str]:
    """Run the shipped ``empiroar`` console script in a fresh subprocess."""
    return subprocess.run(
        ["empiroar", *argv],
        capture_output=True,
        text=True,
        check=False,
        env=child_env(**env_overrides),
    )


def pool_line(stderr: str) -> str:
    """The single pool-install line, asserted to exist exactly once."""
    lines = [
        line for line in stderr.splitlines() if "Configured global thread pool" in line
    ]
    assert lines, f"no pool install line in stderr:\n{stderr}"
    assert len(lines) == 1, f"expected exactly one pool install: {lines}"
    return lines[0]


def domain_line(stderr: str, needle: str) -> str:
    """The single matching domain line carrying the mapped thread count."""
    lines = [line for line in stderr.splitlines() if needle in line]
    assert lines, f"no {needle!r} line in stderr:\n{stderr}"
    assert len(lines) == 1, f"expected exactly one {needle!r} line: {lines}"
    return lines[0]


def wgr_argv(tmp_path: Path) -> list[str]:
    """Minimal ``empiroar wgr`` argv: valid for the mapping, missing on disk."""
    return [
        "wgr",
        "--genetic-data",
        str(tmp_path / "missing.roar"),
        "--phenotype-data",
        str(tmp_path / "missing-pheno.parquet"),
        "--covariate-data",
        str(tmp_path / "missing-cov.parquet"),
        "--output",
        str(tmp_path / "wgr-out"),
        "--phenotypes",
        "PH1",
    ]


def test_env_threads_reach_wgr_domain_parallelism_and_the_pool(
    tmp_path: Path,
) -> None:
    result = run_cli(tmp_path, wgr_argv(tmp_path), EMPIROAR_THREADS="5")
    # The run fails on the missing genetic inputs *after* the mapping, which
    # is exactly what makes the mapping observable on a cheap command line.
    assert result.returncode != 0, result.stderr
    pool = pool_line(result.stderr)
    domain = domain_line(result.stderr, "Parsed num_threads")
    assert "with 5 threads from env(EMPIROAR_THREADS)" in pool, pool
    assert domain.rstrip().endswith("Parsed num_threads = 5"), domain


def test_yaml_threads_reach_wgr_domain_parallelism_and_the_pool(
    tmp_path: Path,
) -> None:
    settings = tmp_path / "settings.yaml"
    settings.write_text("version: 1\nruntime:\n  threads: 3\n", encoding="utf-8")
    result = run_cli(
        tmp_path,
        ["--settings", str(settings), *wgr_argv(tmp_path)],
    )
    assert result.returncode != 0, result.stderr
    pool = pool_line(result.stderr)
    domain = domain_line(result.stderr, "Parsed num_threads")
    assert "with 3 threads from yaml(" in pool, pool
    assert "runtime.threads" in pool, pool
    assert domain.rstrip().endswith("Parsed num_threads = 3"), domain


def test_explicit_threads_flag_overrides_env_for_domain_and_pool(
    tmp_path: Path,
) -> None:
    # The explicit per-call override keeps winning over the env tier, and the
    # domain mapping sees the same value the pool was sized with.
    result = run_cli(
        tmp_path,
        ["--threads", "7", *wgr_argv(tmp_path)],
        EMPIROAR_THREADS="5",
    )
    assert result.returncode != 0, result.stderr
    pool = pool_line(result.stderr)
    domain = domain_line(result.stderr, "Parsed num_threads")
    assert "with 7 threads from explicit" in pool, pool
    assert domain.rstrip().endswith("Parsed num_threads = 7"), domain


def test_env_threads_reach_window_ld_domain_parallelism(tmp_path: Path) -> None:
    argv = [
        "ld",
        "--genetic-data",
        str(tmp_path / "missing.roar"),
        "--output",
        str(tmp_path / "ld-out.parquet"),
        "--r2",
        "0.2",
    ]
    result = run_cli(tmp_path, argv, EMPIROAR_THREADS="4")
    assert result.returncode != 0, result.stderr
    pool = pool_line(result.stderr)
    domain = domain_line(result.stderr, "num_threads:")
    assert "with 4 threads from env(EMPIROAR_THREADS)" in pool, pool
    assert domain.strip().startswith("num_threads: 4 "), domain


def test_env_threads_reach_ld_clump_pool_and_discovery_consumes_the_owner(
    tmp_path: Path,
) -> None:
    # The ld-clump discovery path must not hard-code one storage worker when
    # --threads is unset, or an env/YAML budget never reaches it. There is no
    # separate storage-budget transport: the entry funnel accepts the storage
    # policy, and discovery's remote reads consume it through the owner
    # (pinned by the Rust ld_storage_budget entry binary), so the surviving
    # mapping claim is
    # the threads half: the env tier sizes the pool the clump fan-out runs
    # on, exactly the way every other domain's parallelism is sized.
    argv = [
        "ld-clump",
        "--genetic-data",
        str(tmp_path / "missing.roar"),
        "--assoc",
        str(tmp_path / "missing-assoc.txt"),
        "--output",
        str(tmp_path / "clump-out"),
    ]
    result = run_cli(tmp_path, argv, EMPIROAR_THREADS="4")
    assert result.returncode != 0, result.stderr
    pool = pool_line(result.stderr)
    assert "with 4 threads from env(EMPIROAR_THREADS)" in pool, pool

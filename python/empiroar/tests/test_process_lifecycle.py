"""Whole-process settings lifecycle and diagnostics.

The focused suites of the preceding layers pin each boundary in isolation:
the CLI parse/inspect order (``test_settings_inspection.py``),
the typed Python view and its logger/Rayon preflights
(``test_process_settings.py``), Python logging
(``test_logging.py``), BLAS application and conflicts
(``test_blas_policy*.py``), and the storage first-caller
ordering across entries (the Rust ordering binaries). This module
adds what only a **whole process** can show: a real command driven from
parse through resolution, initialization, analysis, and exit, where every
assertion is an observable value — a log line with its provenance, the
live run log, a named error, a file that exists or does not — rather
than a successful return.

Coverage matrix (each row names the layer that already owns the focused
half):

- **Live run log**: every command with an output root writes the live
  run log beside its metadata, on success and failure alike — the banner
  names the resolved root level and its source as the artifact's first
  line, a default-level success run carries the analysis lines (so the
  artifact cannot be banner-only), a ``warn`` run's log has no info lines,
  and a failed run ends with ``run failed:``.
- **Applied tiers on real runs**: env-only operation with no selected
  file, and explicit > env > YAML precedence, observed through the
  installed pool's provenance line rather than an inspection dump.
- **Invalid inputs on run lines**: a canonical/legacy alias conflict and
  a canonical-vs-backend BLAS thread conflict each stop a complete
  analysis command by name, before any work.
- **Process-scoped logging**: a later request whose log file differs
  from the applied one is refused by name,
  before any work and without opening the refused file.
- **Snapshot/applied parity**: the values the CLI applies are the values
  a Python interpreter inspects under the same inputs, entry point to
  entry point.
- **Storage laziness and conflicts**: a local-only run installs no
  storage runtime; a remote input as the process's first remote entry
  installs the *selected* budget (count and source in the log); a later
  snapshot that disagrees with the installed budget is refused by the
  **preflight before work starts, even when that run touches only local
  paths** — a case the run-level checks cannot see.
- **Child-process isolation**: a parent's in-memory ``configure`` selection
  never reaches a child; the child resolves its own environment and its
  own selected file.

Fresh-process isolation is structural here: every CLI case is a
``subprocess`` child (per ``AGENTS.md``) and every typed-Python case is a
fresh interpreter child, because the applied logger, pool, storage
runtime, and BLAS policy are process-global. No test needs credentials or
network: the remote roots are empty-bucket ``gs:///`` URIs, whose store
construction fails with a named error *after* the checked owner installs
the budget.
"""

from __future__ import annotations

import json
import os
import platform
import random
import signal
import subprocess
import sys
import textwrap
import threading
from dataclasses import dataclass
from pathlib import Path

import pytest

# Every environment input the resolver or a BLAS backend consults (the
# superset test_blas_policy.py scrubs), so no ambient developer state can
# flip an assertion in a child.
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
    "MKL_DYNAMIC",
    "OPENBLAS_NUM_THREADS",
    "OPENBLAS_MAIN_FREE",
    "GOTO_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "BLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

# The BLAS backend thread input the resolver recognizes on this platform
# (mirrors APPLICABLE_BACKEND_THREAD_INPUTS in the resolver: Apple
# Accelerate via VECLIB on macOS, static MKL on linux x86_64, system
# OpenBLAS on linux aarch64). None means an unrecognized target, where the
# conflict test cannot name an applicable input and skips.
if sys.platform == "darwin":
    APPLICABLE_BACKEND_THREAD_INPUT = "VECLIB_MAXIMUM_THREADS"
elif sys.platform == "linux" and platform.machine() in ("x86_64", "AMD64"):
    APPLICABLE_BACKEND_THREAD_INPUT = "MKL_NUM_THREADS"
elif sys.platform == "linux" and platform.machine() == "aarch64":
    APPLICABLE_BACKEND_THREAD_INPUT = "OPENBLAS_NUM_THREADS"
else:  # pragma: no cover - no supported BLAS linkage to conflict with
    APPLICABLE_BACKEND_THREAD_INPUT = None


def child_env(**overrides: str | None) -> dict[str, str]:
    """A deterministic child environment: resolver inputs scrubbed, then set.

    Args:
        **overrides: environment variables applied on top; ``None`` drops
            the variable entirely.

    Returns:
        The child's environment mapping.
    """
    env = {k: v for k, v in os.environ.items() if k not in RESOLVER_ENV_INPUTS}
    for key, value in overrides.items():
        if value is not None:
            env[key] = value
    return env


def run_cli(
    args: list[str], **env_overrides: str | None
) -> subprocess.CompletedProcess[str]:
    """Run the ``empiroar`` console CLI as a fresh subprocess.

    Args:
        args: the CLI argv after the program name.
        **env_overrides: environment variables applied on top of the
            scrubbed base (see :func:`child_env`).

    Returns:
        The completed child process.
    """
    return subprocess.run(
        ["empiroar", *args],
        capture_output=True,
        text=True,
        check=False,
        env=child_env(**env_overrides),
    )


def run_child(
    tmp_path: Path, script: str, **env_overrides: str | None
) -> subprocess.CompletedProcess[str]:
    """Run one Python child script in a fresh interpreter.

    Args:
        tmp_path: directory to write the child script into.
        script: the child's Python source (dedented before writing).
        **env_overrides: environment variables applied on top of the
            scrubbed base (see :func:`child_env`).

    Returns:
        The completed child process. The child prints ``CHILD OK`` on
        success; assertion failures inside it surface as a nonzero exit
        with the traceback on stderr.
    """
    child = tmp_path / "child_script.py"
    child.write_text(textwrap.dedent(script), encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(child)],
        capture_output=True,
        text=True,
        check=False,
        env=child_env(**env_overrides),
    )


def write_settings(path: Path, body: str) -> str:
    """Write a settings document and return its absolute path as a string.

    Args:
        path: the destination file.
        body: the YAML document text.

    Returns:
        The path as a string, the form provenance labels use.
    """
    path.write_text(body, encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------------------
# The tiny local pipeline every successful run needs
# ---------------------------------------------------------------------------

# Fixture shape: small enough that a debug build converts and analyzes it
# in about a second per run, large enough that the analysis reads real
# phenotype signal rather than degenerate covariates.
FIXTURE_SAMPLES = 60
FIXTURE_VARIANTS = 30


@dataclass(frozen=True)
class Pipeline:
    """A converted local roar dataset plus a matching phenotype parquet."""

    root: Path
    dataset: str
    phenotypes: str


def build_pipeline(root: Path, samples: int, variants: int) -> Pipeline:
    """Build a local convert fixture of the given shape under ``root``.

    A deterministic PLINK BED/BIM/FAM triplet (seeded) is converted with
    the real CLI so every later run exercises the same dataset shape a
    user's would. The phenotype frame matches the FAM sample ids, so a
    GWAS run reads real per-sample signal.

    Args:
        root: an existing empty directory to build under.
        samples: number of samples (FAM rows).
        variants: number of variants (BIM rows, split over chr1/chr2).

    Returns:
        The converted dataset and its matching phenotype parquet.
    """
    rng = random.Random(17)

    plink = root / "plink"
    plink.mkdir()
    with (plink / "plink.bim").open("w", encoding="utf-8") as bim:
        for i in range(variants):
            chrom = 1 if i < variants // 2 else 2
            pos = 1000 + i * 100
            bim.write(f"{chrom}\tchr{chrom}:{pos}:A:T\t0\t{pos}\tA\tT\n")
    with (plink / "plink.fam").open("w", encoding="utf-8") as fam:
        for i in range(samples):
            fam.write(f"FAM1\tIND{i:03d}\t0\t0\t{1 + i % 2}\t-9\n")
    with (plink / "plink.bed").open("wb") as bed:
        # SNP-major BED: magic, then one byte per four samples per variant.
        bed.write(bytes([0x6C, 0x1B, 0x01]))
        for _ in range(variants):
            byte = 0
            for j in range(samples):
                genotype = rng.choices((2, 1, 0), weights=(0.5, 0.35, 0.15))[0]
                byte |= genotype << (2 * (j % 4))
                if j % 4 == 3:
                    bed.write(bytes([byte]))
                    byte = 0
            if samples % 4:
                bed.write(bytes([byte]))

    ids = [f"IND{i:03d}" for i in range(samples)]
    age = [40.0 + (i * 7) % 30 for i in range(samples)]
    sex = [float(i % 2) for i in range(samples)]
    height = [0.3 * a + 0.5 * s + rng.gauss(0, 1) for a, s in zip(age, sex)]
    phenotypes = root / "pheno.parquet"
    import polars as pl

    pl.DataFrame({"person_id": ids, "height": height}).write_parquet(phenotypes)

    dataset = str(root / "ds.roar")
    convert = run_cli(
        [
            "convert",
            "--bed",
            str(plink / "plink.bed"),
            "--bim",
            str(plink / "plink.bim"),
            "--fam",
            str(plink / "plink.fam"),
            "--output",
            dataset,
        ],
    )
    assert convert.returncode == 0, convert.stderr
    return Pipeline(
        root=root,
        dataset=dataset,
        phenotypes=str(phenotypes),
    )


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory: pytest.TempPathFactory) -> Pipeline:
    """The tiny fixture shared by the whole module."""
    return build_pipeline(
        tmp_path_factory.mktemp("lifecycle-pipeline"),
        FIXTURE_SAMPLES,
        FIXTURE_VARIANTS,
    )


def gwas_cli_args(pipeline: Pipeline, output: str) -> list[str]:
    """The minimal complete GWAS command line for the fixture."""
    return [
        "gwas",
        "--genetic-data",
        pipeline.dataset,
        "--phenotype-data",
        pipeline.phenotypes,
        "--output",
        output,
    ]


def log_message(line: str) -> str:
    """Strip a plain-format log line's ``[timestamp][LEVEL]`` prefix.

    Args:
        line: one rendered log line (any renderer).

    Returns:
        The message part — the line itself when it carries no such prefix
        (json records, or a renderer without the bracket prefix).
    """
    prefix, sep, message = line.partition("] ")
    if sep and prefix.startswith("[") and "][" in prefix:
        return message
    return line


def pool_log_lines(text: str) -> list[str]:
    """The global-pool install messages of a run's log output."""
    return [
        log_message(line)
        for line in text.splitlines()
        if "Configured global thread pool" in line
    ]


def storage_install_lines(text: str) -> list[str]:
    """The shared storage-runtime install messages of a run's log output."""
    return [
        log_message(line)
        for line in text.splitlines()
        if "Initialized shared storage runtime" in line
    ]


# ---------------------------------------------------------------------------
# The live run log: the resolved level reaches the artifact beside the output
# ---------------------------------------------------------------------------


def gwas_run_log(out: Path) -> tuple[str, str]:
    """Locate the single GWAS run's live run log beside its metadata.

    Args:
        out: the run's output root.

    Returns:
        The run id and the live run log's text content.
    """
    metadata = list((out / "metadata").glob("gwas_run__*.jsonl"))
    assert len(metadata) == 1, f"one run metadata file expected: {metadata}"
    run_id = metadata[0].stem.removeprefix("gwas_run__")
    run_log = out / "logs" / f"gwas_run__{run_id}.log"
    return run_id, run_log.read_text(encoding="utf-8")


def test_gwas_run_log_preserves_the_resolved_root_level(
    pipeline: Pipeline, tmp_path: Path
) -> None:
    # Every command with an output root writes the live run log beside its
    # metadata, through the same filter the console uses. The `warn` run
    # pins the artifact's first line — the banner names the resolved level
    # *and its source*, so the resolved filter provably reached the file —
    # and the negative half: a run resolved to `warn` writes a log whose
    # info lines are all filtered (for this fixture no lines at all,
    # because a clean tiny run emits no warn lines).
    out = tmp_path / "gwas-warn-out"
    result = run_cli(
        gwas_cli_args(pipeline, str(out)),
        EMPIROAR_LOG_LEVEL="warn",
    )
    assert result.returncode == 0, result.stderr
    _, written = gwas_run_log(out)
    first_line = written.splitlines()[0]
    assert first_line == "logging: warn (env(EMPIROAR_LOG_LEVEL))", written[:400]
    assert "[INFO]" not in written, written[:400]
    # The console kept the same level: no info lines there either.
    assert "[INFO]" not in result.stderr

    # The positive half, same command at the default level: the session
    # queue is attached and the analysis lines land in the live artifact —
    # the GWAS sample-load line is the marker. A banner-only success log
    # cannot pass this (the `warn` artifact above is exactly that shape),
    # so the assertion pins the live capture, not just file existence.
    default_out = tmp_path / "gwas-default-out"
    result = run_cli(gwas_cli_args(pipeline, str(default_out)))
    assert result.returncode == 0, result.stderr
    _, default_written = gwas_run_log(default_out)
    default_first = default_written.splitlines()[0]
    assert default_first == "logging: info (default)", default_written[:400]
    assert "Loaded 60 sample IDs from genetic data" in default_written, default_written[
        :400
    ]


def test_a_failed_gwas_run_log_records_the_failure_beside_its_metadata(
    pipeline: Pipeline, tmp_path: Path
) -> None:
    # The failure half of the live-run-log row: a run whose analysis fails
    # still writes the artifact — banner first, the terminal line naming
    # the failure — beside its metadata. The missing genetic input fails
    # inside the run session (the output root and its logs/ exist), after
    # logging is installed, so the live run log is the observable.
    out = tmp_path / "gwas-failed-out"
    result = run_cli(
        [
            "gwas",
            "--genetic-data",
            "/missing/genetic.roar",
            "--phenotype-data",
            pipeline.phenotypes,
            "--output",
            str(out),
        ],
    )
    assert result.returncode != 0, result.stderr
    _, written = gwas_run_log(out)
    failed_first = written.splitlines()[0]
    assert failed_first == "logging: info (default)", written[:400]
    assert "run failed:" in written, written[-400:]


# ---------------------------------------------------------------------------
# Applied tiers on real runs: env-only, and explicit > env > YAML
# ---------------------------------------------------------------------------


def test_no_file_env_only_run_applies_the_env_tiers(
    pipeline: Pipeline, tmp_path: Path
) -> None:
    # No selected document anywhere: env tiers alone drive a successful
    # run, observed through the installed pool's provenance record and the
    # json formatter the env requested.
    out = tmp_path / "gwas-env-out"
    log = tmp_path / "env-run.log"
    result = run_cli(
        gwas_cli_args(pipeline, str(out)),
        EMPIROAR_THREADS="3",
        EMPIROAR_LOG_FORMAT="json",
        EMPIROAR_LOG_FILE=str(log),
    )
    assert result.returncode == 0, result.stderr
    lines = pool_log_lines(log.read_text(encoding="utf-8"))
    assert len(lines) == 1, f"one pool install expected: {lines}"
    # The env format tier reached the tracing engine: the pool line is a
    # JSON record whose message carries the value and the env provenance.
    record = json.loads(lines[0])
    assert (
        record["message"]
        == "Configured global thread pool with 3 threads from env(EMPIROAR_THREADS)"
    )


def test_tier_precedence_on_a_real_run(pipeline: Pipeline, tmp_path: Path) -> None:
    # explicit > env > YAML on a complete command: the pool line names the
    # winning tier, and a YAML-only run names the document tier with the
    # selected file's path in the provenance label.
    settings = write_settings(
        tmp_path / "settings.yaml",
        "version: 1\nruntime:\n  threads: 2\n",
    )

    layered_out = tmp_path / "gwas-layered-out"
    layered_log = tmp_path / "layered-run.log"
    result = run_cli(
        [*gwas_cli_args(pipeline, str(layered_out)), "--threads", "4"],
        EMPIROAR_SETTINGS_FILE=settings,
        EMPIROAR_THREADS="3",
        EMPIROAR_LOG_FILE=str(layered_log),
    )
    assert result.returncode == 0, result.stderr
    assert pool_log_lines(layered_log.read_text(encoding="utf-8")) == [
        "Configured global thread pool with 4 threads from explicit"
    ]

    yaml_out = tmp_path / "gwas-yaml-out"
    yaml_log = tmp_path / "yaml-run.log"
    result = run_cli(
        gwas_cli_args(pipeline, str(yaml_out)),
        EMPIROAR_SETTINGS_FILE=settings,
        EMPIROAR_LOG_FILE=str(yaml_log),
    )
    assert result.returncode == 0, result.stderr
    assert pool_log_lines(yaml_log.read_text(encoding="utf-8")) == [
        f"Configured global thread pool with 2 threads from yaml({settings}, runtime.threads)"
    ]


# ---------------------------------------------------------------------------
# Invalid inputs and alias conflicts on complete run lines
# ---------------------------------------------------------------------------


def test_removed_logging_aliases_do_not_stop_a_run(
    pipeline: Pipeline, tmp_path: Path
) -> None:
    # Removed aliases are ignored, even when mutually inconsistent or invalid.
    out = tmp_path / "ignored-aliases-out"
    result = run_cli(
        [*gwas_cli_args(pipeline, str(out)), "--threads", "2"],
        EMPIROAR_RUST_LOG="debug",
        RUST_LOG="warn",
        LOG_FORMAT="invalid",
        LOG_TARGET="invalid",
    )
    assert result.returncode == 0, result.stderr
    assert "do not resolve to the same value" not in result.stderr
    assert out.exists()


@pytest.mark.skipif(
    APPLICABLE_BACKEND_THREAD_INPUT is None,
    reason="no applicable BLAS backend thread input on this platform",
)
def test_blas_backend_input_conflict_is_a_named_error(
    pipeline: Pipeline, tmp_path: Path
) -> None:
    # A canonical BLAS count conflicting with the applicable backend input
    # is a named error naming both inputs — backend inputs are
    # conflict-checked against the resolved policy, never layered — and it
    # stops a complete run line before any work.
    out = tmp_path / "never-created-out"
    result = run_cli(
        gwas_cli_args(pipeline, str(out)),
        EMPIROAR_BLAS_THREADS="4",
        **{APPLICABLE_BACKEND_THREAD_INPUT: "2"},
    )
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    assert "BLAS thread count conflict" in result.stderr
    assert "EMPIROAR_BLAS_THREADS" in result.stderr
    assert APPLICABLE_BACKEND_THREAD_INPUT in result.stderr
    assert not out.exists()


# ---------------------------------------------------------------------------
# Process-scoped logging: a later, different log file is refused by name
# ---------------------------------------------------------------------------


def test_a_second_run_with_a_different_log_file_is_refused_by_name(
    tmp_path: Path,
) -> None:
    # The explicit log file is process-scoped:
    # the first typed run applies the resolved logging with its file tee,
    # and a second run requesting a *different* file is refused by name
    # before any work — the named error carries both configurations, so
    # the message names both paths — and the refused file is never opened.
    # An embedding process that wants different logging settings must start
    # a separate process.
    first_log = tmp_path / "first-run.log"
    second_log = tmp_path / "second-run.log"
    first_out = tmp_path / "first-out"
    second_out = tmp_path / "second-out"
    result = run_child(
        tmp_path,
        f"""
        from pathlib import Path

        from empiroar.core import EmpiroarError, GwasConfig
        from empiroar.core.settings import ProcessSettingsError

        try:
            GwasConfig(
                "/missing/g", "/missing/p", {str(first_out)!r},
                log={str(first_log)!r},
            ).run()
        except EmpiroarError:
            pass
        else:
            raise AssertionError("the run must fail on missing inputs")
        assert Path({str(first_log)!r}).exists(), "the first run's tee opened its file"

        try:
            GwasConfig(
                "/missing/g", "/missing/p", {str(second_out)!r},
                log={str(second_log)!r},
            ).run()
        except ProcessSettingsError as error:
            message = str(error)
            assert "process logging is already initialized" in message, message
            assert {str(first_log)!r} in message, message
            assert {str(second_log)!r} in message, message
        else:
            raise AssertionError("the second run's different log file must be refused")
        assert not Path({str(second_log)!r}).exists(), (
            "the refused request must not open its file"
        )
        print("CHILD OK")
        """,
    )
    assert result.returncode == 0, result.stderr
    assert "CHILD OK" in result.stdout, "the interpreter survived the refusal"
    assert first_log.exists()
    assert not second_log.exists()
    assert not second_out.exists(), "the refused run stopped before its work"


# ---------------------------------------------------------------------------
# Snapshot/applied parity across entry points
# ---------------------------------------------------------------------------


def test_applied_cli_values_match_the_inspected_snapshot(
    pipeline: Pipeline, tmp_path: Path
) -> None:
    # The values one process *applies* are the values another entry point
    # *inspects* under the same inputs: a Python interpreter's typed
    # snapshot and the CLI's installed pool agree on value and source,
    # and the YAML rust level shows up applied (a debug line in the run's
    # log) exactly where the snapshot says it came from.
    settings = write_settings(
        tmp_path / "settings.yaml",
        "version: 1\nruntime:\n  threads: 2\nlogging:\n  level: debug\n",
    )
    snapshotted = run_child(
        tmp_path,
        f"""
        import json
        from empiroar.core.settings import inspect_process_settings

        snapshot = inspect_process_settings(settings_file={settings!r})
        print(json.dumps(snapshot.to_dict()))
        """,
    )
    assert snapshotted.returncode == 0, snapshotted.stderr
    snapshot = json.loads(snapshotted.stdout)

    out = tmp_path / "gwas-parity-out"
    log = tmp_path / "parity-run.log"
    result = run_cli(
        gwas_cli_args(pipeline, str(out)),
        EMPIROAR_SETTINGS_FILE=settings,
        EMPIROAR_LOG_FILE=str(log),
    )
    assert result.returncode == 0, result.stderr

    threads = snapshot["runtime"]["threads"]
    assert threads == {"source": f"yaml({settings}, runtime.threads)", "value": 2}
    assert pool_log_lines(log.read_text(encoding="utf-8")) == [
        f"Configured global thread pool with 2 threads from yaml({settings}, runtime.threads)"
    ]
    assert snapshot["logging"]["level"] == {
        "source": f"yaml({settings}, logging.level)",
        "value": "DEBUG",
    }
    # The applied level matches the inspected one: the run's own log
    # carries debug lines (the fixture run emits at least one).
    assert "[DEBUG]" in log.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Storage laziness, first remote entry, and the preflight-before-local-work
# ---------------------------------------------------------------------------


def test_local_only_run_installs_no_storage_runtime(
    pipeline: Pipeline, tmp_path: Path
) -> None:
    # A successful local-only typed run installs the pool (exactly once,
    # at the first run) and never the shared storage runtime: no install
    # line, because local paths never consult the budget. The run log file
    # is the observable — every line the process logged is in it.
    log = tmp_path / "local-run.log"
    out = tmp_path / "local-out"
    result = run_child(
        tmp_path,
        f"""
        from empiroar.core import GwasConfig

        run_id = GwasConfig(
            {pipeline.dataset!r},
            {pipeline.phenotypes!r},
            {str(out)!r},
        ).run().run_id
        assert run_id, "the run returned its run id"
        print("CHILD OK")
        """,
        EMPIROAR_LOG_FILE=str(log),
    )
    assert result.returncode == 0, result.stderr
    text = log.read_text(encoding="utf-8")
    # The pool installed exactly once, at the first run, from the default
    # tier (the count itself is machine-dependent and pinned by the
    # parity test instead).
    pool_lines = pool_log_lines(text)
    assert len(pool_lines) == 1, pool_lines
    assert "from default" in pool_lines[0]
    assert storage_install_lines(text) == [], (
        "a local-only run installs no storage runtime"
    )


def test_first_remote_entry_installs_the_selected_budget_and_a_later_local_conflict_is_preflighted(
    pipeline: Pipeline, tmp_path: Path
) -> None:
    # The storage lifecycle in one process, every step an observable:
    #
    # 1. a remote genotype dataset (an empty-bucket ``gs:///`` URI) is the
    #    process's first remote entry — through the typed run funnel it
    #    installs the *selected* env budget, then store construction fails
    #    with the named missing-bucket error (hermetic: no credentials, no
    #    network; the owner's pass precedes the failure);
    # 2. an equal budget from a different tier (explicit configure) is
    #    idempotent — the preflight passes and the second remote entry
    #    fails again on the bucket, never on the budget, adding no second
    #    install line;
    # 3. a *differing* snapshot is refused by the preflight before work
    #    starts even though the refusing run touches only local paths
    #    (and its inputs are local and missing): a named error carrying
    #    both counts and both source labels, its output directory never
    #    created, and the interpreter still alive afterwards.
    log = tmp_path / "storage-run.log"
    missing_bucket = "gs:///no-bucket/dataset.roar"
    remote_out = tmp_path / "remote-out"
    remote_out_2 = tmp_path / "remote-out-2"
    conflict_out = tmp_path / "conflict-out"
    result = run_child(
        tmp_path,
        f"""
        from pathlib import Path

        from empiroar.core import EmpiroarError, GwasConfig
        from empiroar.core.settings import (
            ProcessSettingsError,
            configure_process_settings,
        )

        # 1. First remote entry: installs the selected 5-worker env budget,
        #    then fails on the empty bucket — an analysis error, not a
        #    settings error, so the install demonstrably preceded the work.
        try:
            GwasConfig({missing_bucket!r}, "/missing/p", {str(remote_out)!r}).run()
        except EmpiroarError as error:
            assert "Missing bucket" in str(error), str(error)
        else:
            raise AssertionError("the bucketless remote run must fail")

        # 2. Equal budget from another tier: idempotent preflight, the same
        #    bucket error again, no ProcessSettingsError.
        configure_process_settings(storage_workers=5)
        try:
            GwasConfig({missing_bucket!r}, "/missing/p", {str(remote_out_2)!r}).run()
        except EmpiroarError as error:
            assert "Missing bucket" in str(error), str(error)
        else:
            raise AssertionError("the bucketless remote run must fail again")

        # 3. Differing snapshot on a LOCAL-ONLY run: the preflight refuses
        #    before work — the named conflict carries both counts and both
        #    source labels, and the run's own output never starts.
        configure_process_settings(storage_workers=8)
        try:
            GwasConfig("/missing/g", "/missing/p", {str(conflict_out)!r}).run()
        except ProcessSettingsError as error:
            message = str(error)
            assert "process storage runtime conflict" in message, message
            assert "5 worker(s) from env(EMPIROAR_STORAGE_WORKERS)" in message, message
            assert "8 worker(s) from explicit" in message, message
        else:
            raise AssertionError("the conflicting snapshot must be refused before work")
        assert not Path({str(conflict_out)!r}).exists(), (
            "the conflicting run stopped in its preflight, before setup created its output"
        )
        print("CHILD OK")
        """,
        EMPIROAR_STORAGE_WORKERS="5",
        EMPIROAR_LOG_FILE=str(log),
    )
    assert result.returncode == 0, result.stderr
    assert "CHILD OK" in result.stdout, "the interpreter survived every conflict"
    text = log.read_text(encoding="utf-8")
    # The first remote entry installed exactly the selected budget, once,
    # with its settings source; the equal second entry added nothing.
    assert storage_install_lines(text) == [
        "Initialized shared storage runtime with 5 worker thread(s) "
        "from env(EMPIROAR_STORAGE_WORKERS)"
    ]


# ---------------------------------------------------------------------------
# Child-process isolation: own environment, own selected file
# ---------------------------------------------------------------------------


def test_child_resolves_its_own_environment_and_file_not_the_parent_snapshot(
    pipeline: Pipeline, tmp_path: Path
) -> None:
    # A parent's in-memory ``configure`` selection is process-local: a
    # child spawned from that parent resolves its own environment and its
    # own selected document. The parent records an explicit selection that
    # disagrees with everything the child sees (threads 4, rust level
    # error); the child's applied values follow the child's env/file tier
    # alone — the applied log level proves the parent's ``error`` never
    # leaked, and the inspected provenance proves the child read its own
    # document.
    parent_settings = write_settings(
        tmp_path / "parent-settings.yaml",
        "version: 1\nruntime:\n  threads: 4\n",
    )
    child_settings = write_settings(
        tmp_path / "child-settings.yaml",
        "version: 1\nruntime:\n  threads: 6\n",
    )
    child_log = tmp_path / "child-run.log"
    result = run_child(
        tmp_path,
        f"""
        import json
        import os
        import subprocess
        from pathlib import Path

        from empiroar.core.settings import configure_process_settings

        # The parent records an explicit selection no child could inherit
        # except by leaking in-memory state across processes.
        recorded = configure_process_settings(threads=4, log_level="error")
        assert recorded.runtime.threads.value == 4
        assert recorded.logging.level.value == "ERROR"

        # The child sees only the parent's *environment*, which selects a
        # different document and a different Rust level.
        env = dict(os.environ)
        env.update(
            EMPIROAR_SETTINGS_FILE={child_settings!r},
            EMPIROAR_LOG_LEVEL="debug",
            EMPIROAR_LOG_FILE={str(child_log)!r},
        )
        env.pop("EMPIROAR_THREADS", None)

        child = subprocess.run(
            ["empiroar", *{gwas_cli_args(pipeline, str(tmp_path / "child-gwas-out"))!r}],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        assert child.returncode == 0, child.stderr

        # The child applied its own env level (debug), so the pool install
        # line reached its log file; had the parent's explicit `error`
        # leaked, the file would carry no info lines at all.
        log_text = Path({str(child_log)!r}).read_text(encoding="utf-8")
        assert (
            "Configured global thread pool with 6 threads from yaml("
            + {child_settings!r}
            + ", runtime.threads)"
        ) in log_text, log_text

        inspection = subprocess.run(
            ["empiroar", "--show-effective-settings"],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        assert inspection.returncode == 0, inspection.stderr
        snapshot = json.loads(inspection.stdout)
        # The child's own document supplied the thread tier (the env did
        # not set EMPIROAR_THREADS), with the child's file in the label.
        assert snapshot["runtime"]["threads"] == {{
            "source": "yaml(" + {child_settings!r} + ", runtime.threads)",
            "value": 6,
        }}
        assert snapshot["logging"]["level"] == {{
            "source": "env(EMPIROAR_LOG_LEVEL)",
            "value": "DEBUG",
        }}
        # The parent's explicit selection appears nowhere.
        assert "explicit" not in json.dumps(snapshot)
        print("CHILD OK")
        """,
        EMPIROAR_SETTINGS_FILE=parent_settings,
    )
    assert result.returncode == 0, result.stderr
    assert "CHILD OK" in result.stdout
    assert child_log.exists()


# ---------------------------------------------------------------------------
# Logging output observables: target and format
# ---------------------------------------------------------------------------


def test_log_target_and_format_are_observable(
    pipeline: Pipeline, tmp_path: Path
) -> None:
    # The resolved target and format reach the tracing engine on a real run
    # funnel: `stdout` moves the init lines off stderr entirely, and `json`
    # renders them as structured records. Help is usage-only and initializes
    # neither the logger nor the pool, so it cannot exercise these settings.
    stderr_target = run_cli(gwas_cli_args(pipeline, str(tmp_path / "stderr-out")))
    assert stderr_target.returncode == 0, stderr_target.stderr
    assert pool_log_lines(stderr_target.stderr), stderr_target.stderr
    assert not pool_log_lines(stderr_target.stdout), stderr_target.stdout

    stdout_target = run_cli(
        gwas_cli_args(pipeline, str(tmp_path / "stdout-out")),
        EMPIROAR_LOG_TARGET="stdout",
    )
    assert stdout_target.returncode == 0, stdout_target.stderr
    assert stdout_target.stderr == ""
    assert pool_log_lines(stdout_target.stdout), stdout_target.stdout

    json_format = run_cli(
        gwas_cli_args(pipeline, str(tmp_path / "json-out")),
        EMPIROAR_LOG_TARGET="stdout",
        EMPIROAR_LOG_FORMAT="json",
    )
    assert json_format.returncode == 0, json_format.stderr
    assert json_format.stderr == ""
    records = [
        json.loads(line)
        for line in json_format.stdout.splitlines()
        if line.startswith("{")
    ]
    assert records, json_format.stdout
    pool = next(record for record in records if "thread pool" in record["message"])
    assert pool["severity"] == "INFO"
    # The json record's target is the tracing event target: the pool line is
    # emitted through the `log` crate (bridged into the engine), so its
    # target is the bridge's "log", not a module path.
    assert pool["target"] == "log"


# ---------------------------------------------------------------------------
# Signals: SIGTERM cancels cooperatively and exits 143; SIGINT is unchanged
# ---------------------------------------------------------------------------

# Sized so the analysis keeps running for well over a second after the
# readiness line even in a debug build; the signal lands mid-run, never at
# completion.
SIGNAL_FIXTURE_SAMPLES = 1500
SIGNAL_FIXTURE_VARIANTS = 8000

# The run is only cancellable after this line: the output root and run log
# exist, and the analysis has started.
RUN_STARTED_MARKER = f"Loaded {SIGNAL_FIXTURE_SAMPLES} sample IDs from genetic data"

SIGNAL_TIMEOUT_SECONDS = 60


@pytest.fixture(scope="module")
def signal_pipeline(tmp_path_factory: pytest.TempPathFactory) -> Pipeline:
    """A dataset large enough that a GWAS run outlives the signal delivery."""
    return build_pipeline(
        tmp_path_factory.mktemp("signal-pipeline"),
        SIGNAL_FIXTURE_SAMPLES,
        SIGNAL_FIXTURE_VARIANTS,
    )


@dataclass(frozen=True)
class SignalledRun:
    """The observable result of a GWAS run that was sent a signal mid-run."""

    returncode: int
    stderr: str
    output: Path


def run_gwas_and_signal(
    pipeline: Pipeline, tmp_path: Path, sig: signal.Signals
) -> SignalledRun:
    """Start a GWAS run, send ``sig`` once it is running, and collect the exit.

    Readiness is the run-start log line on stderr rather than a sleep, so the
    signal always arrives while the native analysis is in flight. A watchdog
    kills the child if it never becomes ready or never exits, so a regression
    fails the test instead of hanging it.

    Args:
        pipeline: the dataset to analyze.
        tmp_path: directory for the output root and staging area.
        sig: the signal to deliver.

    Returns:
        The exit status, captured stderr, and the output root.
    """
    out = tmp_path / "out"
    args = [
        *gwas_cli_args(pipeline, str(out)),
        "--working-dir",
        str(tmp_path / "staging"),
    ]
    child = subprocess.Popen(
        ["empiroar", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=child_env(),
    )
    watchdog = threading.Timer(SIGNAL_TIMEOUT_SECONDS, child.kill)
    watchdog.start()
    try:
        assert child.stderr is not None
        seen: list[str] = []
        for line in child.stderr:
            seen.append(line)
            if RUN_STARTED_MARKER in line:
                break
        else:
            pytest.fail(f"run never started: {''.join(seen)[-600:]}")
        child.send_signal(sig)
        remaining_stderr = child.stderr.read()
        assert child.stdout is not None
        child.stdout.read()
        returncode = child.wait()
    finally:
        watchdog.cancel()
        child.kill()
        child.wait()
        for stream in (child.stdout, child.stderr):
            if stream is not None:
                stream.close()
    return SignalledRun(
        returncode=returncode,
        stderr="".join(seen) + remaining_stderr,
        output=out,
    )


@pytest.mark.integration
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal delivery")
def test_sigterm_cancels_the_run_cooperatively_and_exits_143(
    signal_pipeline: Pipeline, tmp_path: Path
) -> None:
    # A batch preemption sends SIGTERM. The console script must unwind
    # through the cancel checkpoints (so the run finalizes its log and
    # metadata) and then exit 143 = 128 + SIGTERM, not die on the default
    # disposition (returncode -15) with nothing written.
    run = run_gwas_and_signal(signal_pipeline, tmp_path, signal.SIGTERM)

    assert run.returncode == 143, run.stderr[-800:]
    assert "Traceback" not in run.stderr, run.stderr[-800:]

    # Where the cancel is observed varies with timing: an early checkpoint
    # closes the log with `run failed: ... cancelled by interrupt`, a later
    # one with `run cancelled:`. Either proves the cooperative unwind ran.
    _, run_log = gwas_run_log(run.output)
    assert "cancelled by interrupt" in run_log or "run cancelled:" in run_log, run_log[
        -400:
    ]
    (metadata_file,) = (run.output / "metadata").glob("gwas_run__*.jsonl")
    record = json.loads(metadata_file.read_text(encoding="utf-8").splitlines()[-1])
    assert record["status"] == "failed", record


@pytest.mark.integration
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal delivery")
def test_sigint_still_surfaces_keyboard_interrupt_and_dies_by_sigint(
    signal_pipeline: Pipeline, tmp_path: Path
) -> None:
    # SIGINT keeps Python's default behavior: KeyboardInterrupt propagates
    # out of main and the interpreter re-raises SIGINT on itself, so the
    # status is -SIGINT (not 143 and not 130).
    run = run_gwas_and_signal(signal_pipeline, tmp_path, signal.SIGINT)

    assert run.returncode == -signal.SIGINT, run.stderr[-800:]
    assert "KeyboardInterrupt" in run.stderr, run.stderr[-800:]

"""Interrupt a sliced ``empiroar gwas``, then resume it.

The binary must be built with ``--features test-hooks``. Its holds park the
run at a known point until it is cancelled, so the signal lands at the same
point on every run:

- ``EMPIROAR_GWAS_TEST_HOLD_AFTER_CHROM=<chrom>[:<phenotype>]`` parks the scan
  the first time it publishes ``<chrom>`` (or, with ``:<phenotype>``, the
  first time in the slice holding that phenotype), once per process, after the
  partitions are published and committed.
- ``EMPIROAR_TEST_HOLD_BEFORE_COMMIT=<chrom>`` parks each compaction of that
  chromosome right after its leaf's atomic upload, before its journal entry
  is committed. SIGKILL only: a cancel releases it.

``EMPIROAR_GWAS_TEST_FAIL_PUBLISH_CHROM=<chrom>`` makes that chromosome's
publication fail, so finalize compacts its partitions unsealed.

The interrupted output is resumed with ``--write-mode append-skip-existing``
and compared with a clean run.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import pyarrow.parquet as pq

from phenotype_slices_bench.arms import Arm
from phenotype_slices_bench.digest import sha256_file
from phenotype_slices_bench.fixture import Fixture, FixtureSpec, build_fixture
from phenotype_slices_bench.fixture import MIXED, chromosome_names, phenotype_ids

BINARY_ENV = "EMPIROAR_BIN"
REQUIRE_BINARY_ENV = "EMPIROAR_REQUIRE_BIN"
HOLD_AFTER_CHROM_ENV = "EMPIROAR_GWAS_TEST_HOLD_AFTER_CHROM"
HOLD_AFTER_CHROM_LOG = "Holding the scan after publishing"
HOLD_BEFORE_COMMIT_ENV = "EMPIROAR_TEST_HOLD_BEFORE_COMMIT"
HOLD_BEFORE_COMMIT_LOG = "Holding before committing"
FAIL_PUBLISH_ENV = "EMPIROAR_GWAS_TEST_FAIL_PUBLISH_CHROM"
JOURNAL_DIR = "_publication_journal"
TIMEOUT_S = 120.0
POLL_S = 0.02
META_FLAGS = ("--meta-min-mac", "0", "--meta-min-cohort-mcc", "0")
FINALIZE_LOG = "Finalizing staging repository"
FINALIZE_TRIGGER_LOG = "Triggering compaction for chromosome"
REPOSITORY_LOG = "Staging results repository initialized: staging="
PENDING_LOG = "Pending compactions in "
PENDING_OUTCOMES = ("none staged", "all compacted", "triggering")
UPLOAD_LOG = "] Wrote: "
MERGE_LOG = "Merging with existing final file"
ORPHAN_RESCAN_LOG = "remaining files after initial compaction"
PUBLISH_DEFERRED_LOG = "finalize publishes the rest"
# Files a run writes into an output root besides its result leaves.
RUN_FILE_DIRS = ("metadata", "logs")

SPEC = FixtureSpec(
    n_samples=400, n_chromosomes=3, variants_per_chromosome=40, n_covariates=2
)

Rows = list[tuple[str, ...]]
Digests = dict[str, str]
Partitions = dict[str, set[str]]


@dataclass(frozen=True)
class ResumeArm:
    """An arm and where its scan hold lands: the first time the scan publishes
    ``chromosome``, or with ``phenotype`` the first time in the slice holding
    it."""

    arm: Arm
    chromosome: str = "chr1"
    phenotype: str | None = None

    def __post_init__(self) -> None:
        if self.arm.memory_budget is not None or self.arm.trait == MIXED:
            raise ValueError(
                f"a resume arm slices one trait by width or not at all, got {self.arm}"
            )

    @property
    def hold(self) -> str:
        return (
            f"{self.chromosome}:{self.phenotype}" if self.phenotype else self.chromosome
        )

    def slices(self) -> list[list[str]]:
        ids = phenotype_ids(self.arm.trait, self.arm.phenotypes)
        width = self.arm.width or len(ids)
        return [ids[i : i + width] for i in range(0, len(ids), width)]

    def published_at_hold(self, fixture: Fixture) -> Partitions:
        """The partition directories published when the scan holds: every
        chromosome of each earlier slice, and the held slice's chromosomes up
        to the held one."""
        chromosomes = chromosome_names(self.arm.chromosomes)
        sets = [name for name, _ in fixture.sample_sets(self.arm.sample_sets)]
        expected: Partitions = {"gwas": set(), "meta": set()}
        for phenotypes in self.slices():
            held = self.phenotype in phenotypes if self.phenotype else True
            last = chromosomes.index(self.chromosome) + 1 if held else len(chromosomes)
            for phenotype in phenotypes:
                for chrom in chromosomes[:last]:
                    expected["meta"].add(f"phenotype_id={phenotype}/chrom={chrom}")
                    expected["gwas"].update(
                        f"sample_set_id={s}/phenotype_id={phenotype}/chrom={chrom}"
                        for s in sets
                    )
            if held:
                return expected
        raise ValueError(f"{self.phenotype} is in no slice of {self.arm}")


# Width 2 of 4 holds after chr1 inside the first slice. Width 3 of 4 holds
# after chr2 of the short second slice, with the whole first slice published.
ARMS = {
    "qt-loco": ResumeArm(Arm("qt", 4, 3, width=2, loco=True, sample_sets=2)),
    "bt": ResumeArm(Arm("bt", 4, 3, width=2, sample_sets=2)),
    "bt-spa": ResumeArm(Arm("bt", 4, 3, width=2, sample_sets=2, correction="spa")),
    "qt-w3-slice2": ResumeArm(
        Arm("qt", 4, 3, width=3, sample_sets=2), "chr2", "qt_0003"
    ),
}


@dataclass(frozen=True)
class Outputs:
    """One run's GWAS and inline-meta output roots and its staging directory."""

    gwas: Path
    meta: Path
    working: Path

    @classmethod
    def under(cls, root: Path) -> Outputs:
        return cls(root / "gwas", root / "meta", root / "staging")

    def roots(self) -> dict[str, Path]:
        return {"gwas": self.gwas, "meta": self.meta}

    def rows(self) -> dict[str, Rows]:
        return {name: result_rows(root) for name, root in self.roots().items()}

    def digests(self) -> dict[str, Digests]:
        return {name: file_digests(root) for name, root in self.roots().items()}

    def leaf_row_counts(self) -> dict[str, dict[str, int]]:
        return {name: leaf_row_counts(root) for name, root in self.roots().items()}

    def stray_files(self) -> set[str]:
        """Files in the output roots that are neither result leaves nor run
        files under ``metadata/`` or ``logs/``, such as an upload's
        ``.publish`` temp file."""
        return {
            f"{name}/{path.relative_to(root).as_posix()}"
            for name, root in self.roots().items()
            if root.is_dir()
            for path in root.rglob("*")
            if path.is_file()
            and path.suffix != ".parquet"
            and path.relative_to(root).parts[0] not in RUN_FILE_DIRS
        }

    def journal_dirs(self) -> int:
        return (
            sum(1 for _ in self.working.rglob(JOURNAL_DIR))
            if self.working.is_dir()
            else 0
        )

    def uncommitted_leaves(self) -> Partitions | None:
        """Result files under each root that a staging journal has not
        committed, relative to their root; ``None`` while the journal is
        changing under the listing."""
        pending = uncommitted_paths(self.working)
        if pending is None:
            return None
        return {
            name: {
                path.relative_to(root).as_posix()
                for path in result_files(root)
                if path in pending
            }
            for name, root in self.roots().items()
        }

    def committed_partitions(self) -> Partitions | None:
        """Partition directories of committed result files under each root, or
        ``None`` while the journal is changing under the listing."""
        pending = uncommitted_paths(self.working)
        if pending is None:
            return None
        return {
            name: {
                path.parent.relative_to(root).as_posix()
                for path in result_files(root)
                if path not in pending
            }
            for name, root in self.roots().items()
        }


def gwas_argv(
    empiroar: Path,
    dataset_args: list[str],
    outputs: Outputs,
    run_id: str,
    write_mode: str,
) -> list[str]:
    return [
        *(str(empiroar), "--threads", "2", "gwas", *dataset_args),
        *("--output", str(outputs.gwas), "--working-dir", str(outputs.working)),
        *("--meta-output-dir", str(outputs.meta), *META_FLAGS),
        *("--run-id", run_id, "--write-mode", write_mode),
    ]


def child_env(hooks: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("EMPIROAR_")}
    # The resume tests read debug-level staging messages for leaf uploads and merges.
    env["EMPIROAR_LOG_LEVEL"] = "DEBUG"
    env["OTEL_SDK_DISABLED"] = "true"
    env.update(hooks or {})
    return env


def result_files(root: Path) -> list[Path]:
    """Result parquet files under ``root``, outside ``metadata/``."""
    if not root.is_dir():
        return []
    return sorted(
        path
        for path in root.rglob("*.parquet")
        if "metadata" not in path.relative_to(root).parts
    )


def result_rows(root: Path) -> Rows:
    """Every row under ``root`` as its hive partition directory and values.

    The partition directory is part of each row, so a row moved to another
    ``phenotype_id`` or ``chrom`` does not compare equal; the file name is
    not, since leaves are named after the run that wrote them. Values are
    ``repr``s in column-name order: floats round-trip exactly and NaN equals
    NaN. The list is sorted, so a duplicated row is an extra element.
    """
    rows: Rows = []
    for path in result_files(root):
        partition = path.parent.relative_to(root).as_posix()
        table = pq.read_table(path)
        names = sorted(table.column_names)
        for record in table.select(names).to_pylist():
            rows.append((partition, *(repr(record[name]) for name in names)))
    return sorted(rows)


def file_digests(root: Path) -> Digests:
    """SHA-256 of every result file by path relative to ``root``."""
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in result_files(root)
    }


def leaf_row_counts(root: Path) -> dict[str, int]:
    """Row count of every result file by path relative to ``root``."""
    return {
        path.relative_to(root).as_posix(): pq.ParquetFile(path).metadata.num_rows
        for path in result_files(root)
    }


def uncommitted_paths(working: Path) -> set[Path] | None:
    """Final paths that a staging journal under ``working`` has not committed.

    Each uncommitted publication is an ``entry-<N>`` directory whose ``path``
    file names the published leaf. A commit renames the directory while this
    lists it, so a vanished file or directory means the journal is changing:
    the result is ``None``, read as not ready yet.
    """
    if not working.is_dir():
        return set()
    try:
        return {
            Path((entry / "path").read_text())
            for entry in working.rglob("entry-*")
            if (entry / "path").is_file()
        }
    except OSError:
        return None


def sidecar_status(output: Path, run_id: str) -> str | None:
    """The run-metadata status of ``run_id``, or ``None`` without a sidecar."""
    path = output / "metadata" / f"gwas_run__{run_id}.jsonl"
    if not path.is_file():
        return None
    return json.loads(path.read_text().splitlines()[-1])["status"]


def repositories(log: str) -> dict[str, str]:
    """Each staging repository the run built: staging directory to final
    output directory."""
    found = {}
    for line in log.splitlines():
        if REPOSITORY_LOG in line:
            staging, final = line.split(REPOSITORY_LOG, 1)[1].split(", final=", 1)
            found[staging] = final.strip()
    return found


def pending_outcomes(log: str) -> dict[str, list[str]]:
    """Each repository's finalize pending-pass outcome lines, by staging
    directory: ``none staged``, ``all compacted`` or ``triggering ...``."""
    outcomes: dict[str, list[str]] = {}
    for line in log.splitlines():
        if PENDING_LOG in line:
            staging, outcome = line.split(PENDING_LOG, 1)[1].split(": ", 1)
            outcomes.setdefault(staging, []).append(outcome.strip())
    return outcomes


def _tail(log: Path) -> str:
    return log.read_text(errors="replace")[-4000:]


def run_to_completion(
    argv: list[str], log: Path, hooks: dict[str, str] | None = None
) -> None:
    """Run ``argv`` to success within ``TIMEOUT_S``; a timeout kills it."""
    with log.open("w") as stderr:
        child = subprocess.Popen(
            argv, env=child_env(hooks), stdout=subprocess.DEVNULL, stderr=stderr
        )
        try:
            returncode = child.wait(timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
            raise RuntimeError(
                f"{log.stem} ran past {TIMEOUT_S:.0f} s:\n{_tail(log)}"
            ) from None
    if returncode != 0:
        raise RuntimeError(f"{log.stem} exited {returncode}:\n{_tail(log)}")


def interrupt_when(
    argv: list[str],
    log: Path,
    sig: signal.Signals,
    hooks: dict[str, str],
    ready: Callable[[str], bool],
) -> int:
    """Run ``argv`` with the ``hooks`` environment; signal once ``ready``.

    ``ready`` sees the run log so far. Returns the exit status, which must not
    be success. A run that exits first was built without ``test-hooks`` or
    never held. The child leads its own session, so the signal never reaches
    this process.
    """
    with log.open("w") as stderr:
        child = subprocess.Popen(
            argv,
            env=child_env(hooks),
            stdout=subprocess.DEVNULL,
            stderr=stderr,
            start_new_session=True,
        )
    try:
        deadline = time.monotonic() + TIMEOUT_S
        while not ready(log.read_text(errors="replace")):
            if child.poll() is not None:
                raise RuntimeError(
                    f"the run exited {child.returncode} before it held at {hooks}; "
                    f"is the binary built with --features test-hooks?\n{_tail(log)}"
                )
            if time.monotonic() >= deadline:
                raise RuntimeError(f"the run never held:\n{_tail(log)}")
            time.sleep(POLL_S)
        os.killpg(child.pid, sig)
        try:
            returncode = child.wait(timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                f"the run did not exit {TIMEOUT_S:.0f} s after {sig.name}:\n{_tail(log)}"
            ) from None
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
    if returncode == 0:
        raise RuntimeError(f"the run succeeded after {sig.name}:\n{_tail(log)}")
    return returncode


@dataclass(frozen=True)
class Resumed:
    """What an interrupted run left behind, and the output once resumed."""

    returncode: int
    interrupted_status: str | None
    journal_dirs: int
    published_digests: dict[str, Digests]
    published_leaf_rows: dict[str, dict[str, int]]
    uncommitted: Partitions
    stray_at_stop: set[str]
    resumed_digests: dict[str, Digests]
    resumed_rows: dict[str, Rows]
    resumed_status: str | None
    stray_after_resume: set[str]
    leftover_entries: set[Path]
    uncommitted_at_stop: set[Path]


def _interrupt_then_resume(
    empiroar: Path,
    fixture: Fixture,
    arm: Arm,
    root: Path,
    interrupt: Callable[[list[str], Outputs], int],
) -> Resumed:
    dataset_args = arm.dataset_args(fixture)
    outputs = Outputs.under(root / "interrupted")
    returncode = interrupt(
        gwas_argv(empiroar, dataset_args, outputs, "interrupted", "overwrite"),
        outputs,
    )
    uncommitted = outputs.uncommitted_leaves()
    pending = uncommitted_paths(outputs.working)
    if uncommitted is None or pending is None:
        raise RuntimeError("the journal changed after the run exited")
    stopped = Resumed(
        returncode=returncode,
        interrupted_status=sidecar_status(outputs.gwas, "interrupted"),
        journal_dirs=outputs.journal_dirs(),
        published_digests=outputs.digests(),
        published_leaf_rows=outputs.leaf_row_counts(),
        uncommitted=uncommitted,
        stray_at_stop=outputs.stray_files(),
        resumed_digests={},
        resumed_rows={},
        resumed_status=None,
        stray_after_resume=set(),
        leftover_entries=set(),
        uncommitted_at_stop=pending,
    )
    run_to_completion(
        gwas_argv(empiroar, dataset_args, outputs, "resumed", "append-skip-existing"),
        root / "resumed.log",
    )
    return replace(
        stopped,
        resumed_digests=outputs.digests(),
        resumed_rows=outputs.rows(),
        resumed_status=sidecar_status(outputs.gwas, "resumed"),
        stray_after_resume=outputs.stray_files(),
        leftover_entries=uncommitted_paths(outputs.working) or set(),
    )


def interrupt_then_resume(
    empiroar: Path,
    fixture: Fixture,
    resume_arm: ResumeArm,
    sig: signal.Signals,
    root: Path,
) -> Resumed:
    """Interrupt with ``sig`` once the scan holds and exactly the partitions
    published by then are committed, then resume the same output."""
    expected = resume_arm.published_at_hold(fixture)

    def interrupt(argv: list[str], outputs: Outputs) -> int:
        return interrupt_when(
            argv,
            root / "interrupted.log",
            sig,
            {HOLD_AFTER_CHROM_ENV: resume_arm.hold},
            lambda log: (
                HOLD_AFTER_CHROM_LOG in log
                and outputs.committed_partitions() == expected
            ),
        )

    return _interrupt_then_resume(empiroar, fixture, resume_arm.arm, root, interrupt)


def kill_before_commit_then_resume(
    empiroar: Path,
    fixture: Fixture,
    arm: Arm,
    root: Path,
    chromosome: str,
    hooks: dict[str, str] | None = None,
) -> Resumed:
    """SIGKILL once a ``chromosome`` leaf is uploaded but its journal entry is
    not committed, then resume the same output. ``hooks`` adds environment,
    such as a publication failure that leaves the commit to finalize."""

    def interrupt(argv: list[str], outputs: Outputs) -> int:
        def ready(log: str) -> bool:
            if HOLD_BEFORE_COMMIT_LOG not in log:
                return False
            uncommitted = outputs.uncommitted_leaves()
            return uncommitted is not None and any(uncommitted.values())

        return interrupt_when(
            argv,
            root / "interrupted.log",
            signal.SIGKILL,
            {HOLD_BEFORE_COMMIT_ENV: chromosome, **(hooks or {})},
            ready,
        )

    return _interrupt_then_resume(empiroar, fixture, arm, root, interrupt)


def clean_run(
    empiroar: Path,
    fixture: Fixture,
    arm: Arm,
    root: Path,
    hooks: dict[str, str] | None = None,
) -> Outputs:
    """An uninterrupted run of ``arm`` under ``root``; its log is
    ``root/clean.log``."""
    outputs = Outputs.under(root)
    root.mkdir(parents=True, exist_ok=True)
    run_to_completion(
        gwas_argv(empiroar, arm.dataset_args(fixture), outputs, "clean", "overwrite"),
        root / "clean.log",
        hooks,
    )
    return outputs


def build_resume_fixture(empiroar: Path, workdir: Path) -> Fixture:
    return build_fixture(SPEC, workdir, empiroar, sha256_file(empiroar))

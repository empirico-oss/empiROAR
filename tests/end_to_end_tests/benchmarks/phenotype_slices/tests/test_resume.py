"""SIGKILL and SIGTERM mid-slice, then ``append-skip-existing``.

The subprocess tests need a binary built with ``--features test-hooks`` in
``$EMPIROAR_BIN``. They skip without one, unless ``$EMPIROAR_REQUIRE_BIN`` is
``1`` (as in CI), which makes a missing binary fail. The row-identity tests
need no binary.
"""

from __future__ import annotations

import os
import signal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from phenotype_slices_bench.arms import Arm
from phenotype_slices_bench.fixture import Fixture, FixtureSpec
from phenotype_slices_bench.resume import (
    ARMS,
    BINARY_ENV,
    FAIL_PUBLISH_ENV,
    FINALIZE_LOG,
    FINALIZE_TRIGGER_LOG,
    HOLD_BEFORE_COMMIT_LOG,
    MERGE_LOG,
    PENDING_OUTCOMES,
    ORPHAN_RESCAN_LOG,
    PUBLISH_DEFERRED_LOG,
    REQUIRE_BINARY_ENV,
    SPEC,
    UPLOAD_LOG,
    Outputs,
    Resumed,
    ResumeArm,
    build_resume_fixture,
    clean_run,
    file_digests,
    interrupt_then_resume,
    pending_outcomes,
    repositories,
    kill_before_commit_then_resume,
    result_rows,
    uncommitted_paths,
)


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


ROW = {"genetic_entity_id": "chr1:1:A:G", "p_value": 0.25, "beta": float("nan")}
LEAF = Path("sample_set_id=pop0/phenotype_id=qt_0000/chrom=chr1")


def test_rows_ignore_file_names_and_match_nan(tmp_path: Path) -> None:
    _write(tmp_path / "a" / LEAF / "clean.parquet", [ROW])
    _write(tmp_path / "b" / LEAF / "resumed.parquet", [ROW])
    assert result_rows(tmp_path / "a") == result_rows(tmp_path / "b")


def test_rows_carry_the_hive_partition(tmp_path: Path) -> None:
    swapped = Path("sample_set_id=pop0/phenotype_id=qt_0001/chrom=chr1")
    _write(tmp_path / "a" / LEAF / "data.parquet", [ROW])
    _write(tmp_path / "b" / swapped / "data.parquet", [ROW])
    assert result_rows(tmp_path / "a") != result_rows(tmp_path / "b")


def test_a_duplicated_row_does_not_match(tmp_path: Path) -> None:
    _write(tmp_path / "a" / LEAF / "data.parquet", [ROW])
    _write(tmp_path / "b" / LEAF / "first.parquet", [ROW])
    _write(tmp_path / "b" / LEAF / "second.parquet", [ROW])
    assert result_rows(tmp_path / "a") != result_rows(tmp_path / "b")


def test_rows_skip_run_metadata(tmp_path: Path) -> None:
    _write(tmp_path / LEAF / "data.parquet", [ROW])
    _write(tmp_path / "metadata" / "profile.parquet", [{"x": 1}])
    assert [row[0] for row in result_rows(tmp_path)] == [LEAF.as_posix()]
    assert list(file_digests(tmp_path)) == [f"{LEAF.as_posix()}/data.parquet"]


def test_digests_change_with_the_bytes(tmp_path: Path) -> None:
    _write(tmp_path / LEAF / "data.parquet", [ROW])
    before = file_digests(tmp_path)
    _write(tmp_path / LEAF / "data.parquet", [{**ROW, "p_value": 0.5}])
    assert file_digests(tmp_path) != before


def test_uncommitted_paths_read_each_journal_entry(tmp_path: Path) -> None:
    journal = tmp_path / "run" / "journal"
    for index, leaf in enumerate(["/out/a.parquet", "/out/b.parquet"]):
        (journal / f"entry-{index}").mkdir(parents=True)
        (journal / f"entry-{index}" / "path").write_text(leaf)
    (journal / "entry-9").mkdir()
    assert uncommitted_paths(tmp_path) == {
        Path("/out/a.parquet"),
        Path("/out/b.parquet"),
    }
    assert uncommitted_paths(tmp_path / "missing") == set()


def test_an_entry_committed_while_listing_reads_as_not_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = tmp_path / "journal" / "entry-0"
    entry.mkdir(parents=True)
    (entry / "path").write_text("/out/a.parquet")

    def renamed(_: Path, **__: object) -> str:
        raise FileNotFoundError("entry-0 was renamed to committed-0")

    monkeypatch.setattr(Path, "read_text", renamed)
    assert uncommitted_paths(tmp_path) is None


def test_the_hold_names_the_partitions_published_by_then(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path, FixtureSpec(n_samples=4))
    later = ResumeArm(Arm("qt", 4, 3, width=3, sample_sets=2), "chr2", "qt_0003")
    published = later.published_at_hold(fixture)
    assert len(published["gwas"]) == 2 * (3 * 3 + 1 * 2)
    assert len(published["meta"]) == 3 * 3 + 1 * 2
    assert "phenotype_id=qt_0003/chrom=chr2" in published["meta"]
    assert "phenotype_id=qt_0003/chrom=chr3" not in published["meta"]
    first = ResumeArm(Arm("qt", 4, 3, width=2, sample_sets=2))
    assert first.published_at_hold(fixture)["meta"] == {
        "phenotype_id=qt_0000/chrom=chr1",
        "phenotype_id=qt_0001/chrom=chr1",
    }


@pytest.mark.parametrize(
    "arm", [Arm("qt", 4, 3, memory_budget="auto"), Arm("mixed", 4, 3, width=2)]
)
def test_a_resume_arm_needs_known_single_trait_slices(arm: Arm) -> None:
    with pytest.raises(ValueError, match="resume arm"):
        ResumeArm(arm)


def test_only_a_hidden_parquet_publish_temp_counts_as_an_upload_temp() -> None:
    assert _is_upload_temp(
        "meta/phenotype_id=bt_0000/chrom=chr1/.interrupted-part-001.parquet.publish"
    )
    assert not _is_upload_temp("gwas/x/interrupted-part-001.parquet.publish")
    assert not _is_upload_temp("gwas/x/.interrupted-part-001.parquet")
    assert not _is_upload_temp("gwas/x/notes.txt")


def _binary() -> Path | None:
    value = os.environ.get(BINARY_ENV)
    return Path(value).resolve() if value and Path(value).is_file() else None


needs_binary = pytest.mark.skipif(
    _binary() is None and os.environ.get(REQUIRE_BINARY_ENV) != "1",
    reason=f"set ${BINARY_ENV} to an empiroar built with --features test-hooks",
)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Fixture]:
    empiroar = _binary()
    if empiroar is None:
        pytest.fail(
            f"${REQUIRE_BINARY_ENV}=1 but ${BINARY_ENV} "
            f"({os.environ.get(BINARY_ENV)!r}) is not a file"
        )
    workdir = tmp_path_factory.mktemp("resume-fixtures")
    return empiroar, build_resume_fixture(empiroar, workdir)


@pytest.fixture(scope="module")
def clean(
    built: tuple[Path, Fixture], tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Outputs]:
    empiroar, fixture = built
    root = tmp_path_factory.mktemp("resume-clean")
    outputs = {
        name: clean_run(empiroar, fixture, resume_arm.arm, root / name)
        for name, resume_arm in ARMS.items()
    }
    for name, resume_arm in ARMS.items():
        arm = resume_arm.arm
        partitions = {
            root_name: {row[0] for row in rows}
            for root_name, rows in outputs[name].rows().items()
        }
        assert len(partitions["gwas"]) == (
            arm.sample_sets * arm.phenotypes * arm.chromosomes
        )
        assert len(partitions["meta"]) == arm.phenotypes * arm.chromosomes
    return outputs


def _assert_whole(
    leaves: dict[str, set[str]] | dict[str, dict[str, int]],
    resumed: Resumed,
    clean: Outputs,
) -> None:
    """Each leaf holds every row its partition has in a clean run: a row per
    variant in GWAS, and in meta every variant whose cohort rows meta admits
    (a Fisher's-exact BT row is not)."""
    for name, rows in clean.rows().items():
        expected: dict[str, int] = {}
        for row in rows:
            expected[row[0]] = expected.get(row[0], 0) + 1
        for leaf in leaves[name]:
            partition = Path(leaf).parent.as_posix()
            assert resumed.published_leaf_rows[name][leaf] == expected[partition], leaf
            if name == "gwas":
                assert expected[partition] == SPEC.variants_per_chromosome, leaf


def _is_upload_temp(stray: str) -> bool:
    """A hidden ``.<leaf>.parquet.publish`` temp file: an upload the kill
    interrupted before its rename."""
    name = Path(stray).name
    return name.startswith(".") and name.endswith(".parquet.publish")


def _assert_resumed_as_clean(
    resumed: Resumed, clean: Outputs, upload_temps: bool = False
) -> None:
    """The resume equals a clean run; every file in the output when the run
    stopped is byte-identical after it; and the only journal entries left in
    staging are the stopped run's uncommitted ones. No stray file is in the
    output, except with ``upload_temps``: a SIGKILL while another
    compaction is uploading leaves that upload's hidden temp file, which
    holds no leaf, so the resume rewrites the partition and nothing removes
    the temp file."""
    assert resumed.resumed_status == "ok"
    expected = clean.rows()
    for name, rows in resumed.resumed_rows.items():
        assert rows == expected[name], f"{name} rows differ from a clean run"
        before = resumed.published_digests[name]
        after = resumed.resumed_digests[name]
        assert {leaf: after.get(leaf) for leaf in before} == before, (
            f"{name}: a file in the output when the run stopped changed on resume"
        )
    if upload_temps:
        assert all(map(_is_upload_temp, resumed.stray_at_stop)), resumed.stray_at_stop
        assert resumed.stray_after_resume == resumed.stray_at_stop
    else:
        assert resumed.stray_at_stop == set()
        assert resumed.stray_after_resume == set()
    assert resumed.leftover_entries == resumed.uncommitted_at_stop


@needs_binary
@pytest.mark.parametrize("arm_name", sorted(ARMS))
@pytest.mark.parametrize("sig", [signal.SIGKILL, signal.SIGTERM], ids=lambda s: s.name)
def test_a_resume_after_a_mid_slice_signal_equals_a_clean_run(
    built: tuple[Path, Fixture],
    clean: dict[str, Outputs],
    tmp_path: Path,
    arm_name: str,
    sig: signal.Signals,
) -> None:
    empiroar, fixture = built
    resume_arm = ARMS[arm_name]
    resumed = interrupt_then_resume(empiroar, fixture, resume_arm, sig, tmp_path)

    if sig == signal.SIGKILL:
        assert resumed.returncode == -signal.SIGKILL
        assert resumed.interrupted_status is None, "SIGKILL writes no sidecar"
    else:
        assert resumed.interrupted_status == "failed"
    # Both repositories journaled their publications, and every partition
    # published by the hold survives, committed and whole; nothing else does.
    assert resumed.journal_dirs == 2
    published = {
        name: {Path(leaf).parent.as_posix() for leaf in leaves}
        for name, leaves in resumed.published_leaf_rows.items()
    }
    assert published == resume_arm.published_at_hold(fixture)
    assert resumed.uncommitted == {"gwas": set(), "meta": set()}
    _assert_whole(resumed.published_leaf_rows, resumed, clean[arm_name])
    _assert_resumed_as_clean(resumed, clean[arm_name])


def _assert_kill_left_uncommitted_leaves(resumed: Resumed, chromosome: str) -> None:
    """The kill left at least one uploaded, uncommitted leaf on the held
    chromosome. Leaves on other chromosomes may be uncommitted too (another
    compaction in flight); the callers require every uncommitted leaf whole
    and byte-identical after the resume."""
    assert resumed.returncode == -signal.SIGKILL
    assert resumed.interrupted_status is None
    held = [
        leaf
        for leaves in resumed.uncommitted.values()
        for leaf in leaves
        if f"/chrom={chromosome}/" in f"/{leaf}"
    ]
    assert held, f"the kill missed the window on {chromosome}: {resumed.uncommitted}"


@needs_binary
@pytest.mark.parametrize("arm_name", ["bt", "qt-loco"])
def test_a_sigkill_before_a_sealed_partition_commits_resumes_to_a_clean_run(
    built: tuple[Path, Fixture],
    clean: dict[str, Outputs],
    tmp_path: Path,
    arm_name: str,
) -> None:
    """A published partition is compacted only once it is sealed (every
    accepted write has landed), and the local upload is an atomic rename, so
    a leaf uploaded before its journal commit is whole. Nothing reads the
    journal after a kill: the resume keeps the leaf as published."""
    empiroar, fixture = built
    resumed = kill_before_commit_then_resume(
        empiroar, fixture, ARMS[arm_name].arm, tmp_path, "chr1"
    )

    _assert_kill_left_uncommitted_leaves(resumed, "chr1")
    _assert_whole(resumed.uncommitted, resumed, clean[arm_name])
    _assert_resumed_as_clean(resumed, clean[arm_name], upload_temps=True)


def _assert_each_leaf_uploaded_once(log: str, outputs: Outputs) -> None:
    """Every result leaf was uploaded by exactly one compaction, and none
    merged an existing leaf, so no before-image was captured."""
    uploads = [
        line.split(UPLOAD_LOG, 1)[1] for line in log.splitlines() if UPLOAD_LOG in line
    ]
    leaves = sum(len(rows) for rows in outputs.leaf_row_counts().values())
    assert len(uploads) == len(set(uploads)) == leaves
    assert MERGE_LOG not in log
    assert ORPHAN_RESCAN_LOG not in log


@needs_binary
@pytest.mark.parametrize("arm_name", sorted(ARMS))
def test_finalize_uploads_nothing_when_every_partition_publishes(
    built: tuple[Path, Fixture], clean: dict[str, Outputs], arm_name: str
) -> None:
    """Each repository's finalize runs its pending-compaction pass once and
    reports one outcome: nothing staged, all compacted, or the chromosomes
    it resubmits, those with a partition whose on-publish compaction has not
    finished (timing-dependent; a debug build always has some). A
    resubmitted partition is sealed and its compaction already consumed its
    staged batches, so the rerun uploads nothing: every leaf has exactly one
    upload, from the compaction its publication started."""
    outputs = clean[arm_name]
    log = (outputs.gwas.parent / "clean.log").read_text()
    outcomes = pending_outcomes(log)
    assert set(outcomes) == set(repositories(log))
    assert len(outcomes) == 2
    for staging, lines in outcomes.items():
        assert len(lines) == 1, (staging, lines)
        assert lines[0].startswith(PENDING_OUTCOMES), (staging, lines)
    _assert_each_leaf_uploaded_once(log, outputs)


def _gwas_pending_outcome(log: str, outputs: Outputs) -> str:
    """The pending-pass outcome of the repository publishing to the GWAS
    output."""
    staging = next(
        staging
        for staging, final in repositories(log).items()
        if Path(final) == outputs.gwas
    )
    [outcome] = pending_outcomes(log)[staging]
    return outcome


@needs_binary
@pytest.mark.parametrize("arm_name", ["bt", "qt-loco"])
def test_a_failed_publication_is_compacted_at_finalize_to_a_clean_run(
    built: tuple[Path, Fixture],
    clean: dict[str, Outputs],
    tmp_path: Path,
    arm_name: str,
) -> None:
    """The one way an unsealed partition reaches finalize: its publication
    failed, so finalize publishes it. It still writes a clean run's rows."""
    empiroar, fixture = built
    faulted = clean_run(
        empiroar,
        fixture,
        ARMS[arm_name].arm,
        tmp_path,
        {FAIL_PUBLISH_ENV: "chr2"},
    )
    log = (tmp_path / "clean.log").read_text()
    assert PUBLISH_DEFERRED_LOG in log
    outcome = _gwas_pending_outcome(log, faulted)
    assert outcome.startswith("triggering") and '"chr2"' in outcome, outcome
    _assert_each_leaf_uploaded_once(log, faulted)
    assert faulted.rows() == clean[arm_name].rows()


@needs_binary
@pytest.mark.parametrize("arm_name", ["bt", "qt-loco"])
def test_a_sigkill_in_finalize_compaction_resumes_to_a_clean_run(
    built: tuple[Path, Fixture],
    clean: dict[str, Outputs],
    tmp_path: Path,
    arm_name: str,
) -> None:
    """chr2 fails to publish, so its partitions reach finalize unsealed. The
    kill lands after one of their leaves is uploaded and before the run's
    journal discard would commit it. Finalize compacts only after every
    writer has joined, so the leaf holds the partition's every row, and the
    resume keeps it."""
    empiroar, fixture = built
    resumed = kill_before_commit_then_resume(
        empiroar,
        fixture,
        ARMS[arm_name].arm,
        tmp_path,
        "chr2",
        {FAIL_PUBLISH_ENV: "chr2"},
    )

    log = (tmp_path / "interrupted.log").read_text()
    assert PUBLISH_DEFERRED_LOG in log
    outcome = _gwas_pending_outcome(log, Outputs.under(tmp_path / "interrupted"))
    assert outcome.startswith("triggering") and '"chr2"' in outcome, outcome
    trigger = log.index(f"{FINALIZE_TRIGGER_LOG} chr2 ")
    assert log.index(FINALIZE_LOG) < trigger < log.index(HOLD_BEFORE_COMMIT_LOG)
    _assert_kill_left_uncommitted_leaves(resumed, "chr2")
    _assert_whole(resumed.uncommitted, resumed, clean[arm_name])
    _assert_resumed_as_clean(resumed, clean[arm_name], upload_temps=True)

"""Live GCS round-trip integration test.

A real ``convert`` writes a small dataset to ``gs://`` and the objects are read
back. The storage layer on its own is covered by the Rust ObjectStoreBackend
probe (``crates/empiroar-storage/tests/gcs_object_store_backend.rs``); this test
covers the command's result writer and the Python reader on top of it, using an
inlined PLINK triplet and no fixtures.

The shape mirrors ``test_s3_round_trip_integration.py`` deliberately:
one real command writing to a remote prefix, objects read back through the
repo's own reader, best-effort cleanup. Both live tests then behave the same way
and there is one pattern to learn rather than two.

Read-back goes through the public :class:`~empiroar.results.filesystem.ResultStorage`
``from_gcs`` API rather than a hand-built ``GCSStore``, so the bearer-token
credential provider in ``empiroar/results/filesystem.py`` is covered too -- the
same variable the Rust writer honours, driving both sides of the round trip from
one credential.

It is skipped unless ``EMPIROAR_GCS_TEST_BUCKET`` names a writable bucket::

    gcloud auth application-default login   # `authorized_user` ADC parses directly
    export EMPIROAR_GCS_TEST_BUCKET=example-bucket
    just py-test -m integration -k gcs_round_trip

This is a manual, opt-in test: no CI job sets the bucket, so it skips in CI. For
an ``external_account`` ADC (e.g. workload identity), which ``object_store``
cannot decode, export ``EMPIROAR_GCS_BEARER_TOKEN`` from
``gcloud auth print-access-token`` instead. See ``docs/user-guide/cloud-storage.md``.

Process thread budget: CI's ``python-integration-tests`` job runs every
``integration``-marked test in one ``pytest`` process, and this convert is
that process's first native run (collection order), so its resolved
``threads`` installs the global Rayon pool for every later in-process run.
The construction below pins ``threads=1`` -- the budget the workflows session
fixture's convert and the S3 round-trip already request -- so all in-process
integration runs agree under the checked pool owner instead of conflicting.
``test_integration_thread_budget.py`` replays that ordered agreement in a
hermetic child process, credential-free, so a reverted pin fails locally
rather than resurfacing as a CI-only fixture failure.
"""

from __future__ import annotations

import json
import os
import pathlib
import uuid
import warnings

import pytest

pytest.importorskip("empiroar.core._empiroar")

from empiroar.core import ConvertConfig
from empiroar.results.filesystem import ResultStorage

# Minimal PLINK triplet: 3 variants across two chromosomes (chr1 x2, chr2 x1),
# 2 samples. Inlined so this module stays self-contained (same fixture as
# test_s3_round_trip_integration.py).
_PLINK_BED_MAGIC = bytes([0x6C, 0x1B, 0x01])

_BUCKET_ENV = "EMPIROAR_GCS_TEST_BUCKET"
_PREFIX_ENV = "EMPIROAR_GCS_TEST_PREFIX"
_DEFAULT_TEST_PREFIX = "gcs-round-trip"


def _write_mini_plink(dir_path: pathlib.Path) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    bim_lines = [
        f"{chrom}\tchr{chrom}:{pos}:A:T\t0\t{pos}\tA\tT"
        for chrom, pos in (("1", 1000), ("1", 1100), ("2", 2000))
    ]
    (dir_path / "mini.bim").write_text("\n".join(bim_lines) + "\n", encoding="utf-8")
    (dir_path / "mini.fam").write_text(
        "FAM1\tIND1\t0\t0\t1\t-9\nFAM1\tIND2\t0\t0\t2\t-9\n", encoding="utf-8"
    )
    (dir_path / "mini.bed").write_bytes(
        _PLINK_BED_MAGIC
        + bytes([0b00_01_10_11, 0b00_00_00_00, 0b01_01_01_01, 0b10_10_10_10])
    )


def build_convert_config(output_path: str, plink_dir: pathlib.Path) -> ConvertConfig:
    """The typed convert config this module's round-trip run requests.

    Extracted so the hermetic process-budget regression in
    ``test_integration_thread_budget.py`` can run this module's *actual*
    construction (by importing this module from a child interpreter) without
    GCS credentials, pinning the budget convention alongside the live run.

    Args:
        output_path: destination the convert writes to -- the live test's
            ``gs://`` prefix, or a local directory in the budget regression.
        plink_dir: directory holding the ``mini`` PLINK triplet written by
            :func:`_write_mini_plink`.

    Returns:
        The typed ``ConvertConfig`` whose in-process ``run()`` the live
        round-trip executes in the shared pytest process.
    """
    return ConvertConfig(
        output_path,
        chromosomes=None,
        bed=str(plink_dir / "mini.bed"),
        bim=str(plink_dir / "mini.bim"),
        fam=str(plink_dir / "mini.fam"),
        write_mode="error-if-exists",
        optimize_layout=False,
        # One explicit thread budget for the whole shared pytest process:
        # CI's python-integration-tests job runs every
        # ``integration``-marked test in one process, this convert is that
        # process's first native run (collection order), and every later
        # in-process run -- the workflows session fixture's convert
        # requests ``threads=1`` -- must agree with the budget it
        # installs. Without the pin the first install resolves the default
        # ``num_cpus`` budget and the fixture's request conflicts. Same
        # convention as the S3 round-trip and the unit suite's in-process
        # runs (``test_convert_run_handle.py``, ``test_ld.py``).
        threads=1,
    )


@pytest.fixture
def gcs_test_bucket() -> str:
    bucket = os.environ.get(_BUCKET_ENV, "").strip()
    if not bucket:
        pytest.skip(
            f"{_BUCKET_ENV} not set; skipping live GCS round-trip "
            "(see this module's docstring for the local recipe)"
        )
    return bucket.removeprefix("gs://").strip("/")


# NOTE: the ``integration`` marker selects this test into CI's
# python-integration-tests job, while python-ci deselects it with
# ``-m "not integration"``. CI sets no EMPIROAR_GCS_TEST_BUCKET, so the
# ``gcs_test_bucket`` fixture's env-based skip makes this a manual, opt-in test.
@pytest.mark.integration
def test_gcs_round_trip_convert_writes_and_reads_back(
    gcs_test_bucket: str,
    tmp_path: pathlib.Path,
) -> None:
    """convert writes a partitioned dataset to gs:// and the objects read back."""
    plink_dir = tmp_path / "plink_in"
    _write_mini_plink(plink_dir)

    # Unique prefix per run isolates concurrent/repeat runs within a shared bucket.
    base_prefix = (
        os.environ.get(_PREFIX_ENV, "").strip().strip("/") or _DEFAULT_TEST_PREFIX
    )
    prefix = f"{base_prefix}/{uuid.uuid4().hex}"
    output_path = f"gs://{gcs_test_bucket}/{prefix}"

    storage = ResultStorage.from_gcs(bucket=gcs_test_bucket, root_prefix=prefix)
    try:
        handle = build_convert_config(output_path, plink_dir).run()
        assert handle.output_path == output_path

        objects = [
            (path, size)
            for batch in storage.iter_objects()
            for path, size in zip(
                batch["path"].to_pylist(), batch["size"].to_pylist(), strict=True
            )
        ]
        paths = [path for path, _ in objects]
        assert paths, f"convert wrote no objects under {output_path!r}"

        # The dataset landed: a metadata sidecar and per-chromosome parquet parts.
        metadata_key = f"{prefix}/metadata.json"
        assert metadata_key in paths, f"missing {metadata_key!r} in {paths!r}"
        parquet = [
            (path, size)
            for path, size in objects
            if path.startswith(f"{prefix}/chrom=") and path.endswith(".parquet")
        ]
        assert parquet, f"no chrom=*/*.parquet objects in {paths!r}"
        assert all(size > 0 for _, size in parquet), (
            f"empty parquet part(s): {parquet!r}"
        )

        # Metadata is real JSON covering both input chromosomes, read back through
        # the PyArrow filesystem so the read path is exercised as well as listing.
        metadata_fs_path = storage.resolve_output_relative("metadata.json")
        with storage.filesystem.open_input_file(metadata_fs_path) as handle_in:
            metadata = json.loads(handle_in.readall())
        chroms = {m["chrom"] for m in metadata["file_mappings"]}
        assert chroms == {"chr1", "chr2"}, chroms
    finally:
        # Best-effort cleanup of this run's prefix. Swallow errors so a cleanup
        # failure can't mask the real assertion failure from the try body.
        try:
            # Listing is materialized before the first delete: iter_objects yields
            # paged batches straight from the store, and mutating the prefix mid-scan
            # would leave the tail of the listing undefined.
            leftover = [
                store_path
                for batch in storage.iter_objects()
                for store_path in batch["path"].to_pylist()
            ]
            for store_path in leftover:
                storage.filesystem.delete_file(f"{gcs_test_bucket}/{store_path}")
        except Exception as exc:  # noqa: BLE001 - cleanup is best-effort
            warnings.warn(
                f"GCS cleanup failed for prefix {prefix!r}: {exc}", stacklevel=2
            )

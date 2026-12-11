"""Live S3 round trip: Rust convert writes objects that obstore reads back.

Both clients use the same AWS environment. With a local MinIO or other
S3-compatible service running (see ``docs/user-guide/cloud-storage.md``)::

    export AWS_ENDPOINT_URL_S3=http://localhost:9000 AWS_ALLOW_HTTP=true
    export AWS_ACCESS_KEY_ID=minioadmin AWS_SECRET_ACCESS_KEY=minioadmin
    export AWS_REGION=us-east-1
    aws --endpoint-url "$AWS_ENDPOINT_URL_S3" s3 mb s3://empiroar-test
    just py-test -m integration -k s3_round_trip

The test skips without ``AWS_ENDPOINT_URL_S3`` or ``AWS_ENDPOINT_URL``.
Set ``EMPIROAR_S3_TEST_BUCKET`` to use a different test bucket.
"""

from __future__ import annotations

import json
import os
import pathlib
import uuid
import warnings

import pytest

pytest.importorskip("empiroar.core._empiroar")

import obstore
from obstore.store import S3Store

from empiroar.core import ConvertConfig

# Minimal PLINK triplet: 3 variants across two chromosomes (chr1 x2, chr2 x1),
# 2 samples. Inlined so this module stays self-contained (mirrors the fixture in
# empiroar-testkit's test_convert_concurrent_e2e.py).
_PLINK_BED_MAGIC = bytes([0x6C, 0x1B, 0x01])

_DEFAULT_TEST_BUCKET = "empiroar-test"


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


@pytest.fixture
def s3_bucket() -> str:
    if not (
        os.environ.get("AWS_ENDPOINT_URL_S3") or os.environ.get("AWS_ENDPOINT_URL")
    ):
        pytest.skip("Set AWS_ENDPOINT_URL_S3 or AWS_ENDPOINT_URL to a test store")
    if not (
        os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY")
    ):
        pytest.skip(
            "The test store requires AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY"
        )
    return os.environ.get("EMPIROAR_S3_TEST_BUCKET", "").strip() or _DEFAULT_TEST_BUCKET


@pytest.mark.integration
def test_s3_round_trip_convert_writes_and_reads_back(
    s3_bucket: str,
    tmp_path: pathlib.Path,
) -> None:
    """convert writes a partitioned dataset to s3:// and the objects read back."""
    plink_dir = tmp_path / "plink_in"
    _write_mini_plink(plink_dir)

    # Unique prefix per run isolates concurrent/repeat runs within a shared bucket.
    prefix = f"s3-round-trip/{uuid.uuid4().hex}"
    output_path = f"s3://{s3_bucket}/{prefix}"

    store = S3Store(s3_bucket)
    try:
        handle = ConvertConfig(
            output_path,
            chromosomes=None,
            bed=str(plink_dir / "mini.bed"),
            bim=str(plink_dir / "mini.bim"),
            fam=str(plink_dir / "mini.fam"),
            write_mode="error-if-exists",
            optimize_layout=False,
            # One explicit thread budget for the whole shared pytest
            # process: every native in-process run in the
            # suite agrees on 1, matching the pool the first run installs.
            threads=1,
        ).run()
        assert handle.output_path == output_path

        objects = obstore.list(store, prefix=prefix).collect()
        paths = [meta["path"] for meta in objects]
        assert paths, f"convert wrote no objects under {output_path!r}"

        # The dataset landed: a metadata sidecar and per-chromosome parquet parts.
        metadata_key = f"{prefix}/metadata.json"
        assert metadata_key in paths, f"missing {metadata_key!r} in {paths!r}"
        parquet = [
            meta
            for meta in objects
            if meta["path"].startswith(f"{prefix}/chrom=")
            and meta["path"].endswith(".parquet")
        ]
        assert parquet, f"no chrom=*/*.parquet objects in {paths!r}"
        assert all(meta["size"] > 0 for meta in parquet), "empty parquet part(s)"

        # Metadata is real JSON covering both input chromosomes.
        metadata = json.loads(obstore.get(store, metadata_key).bytes().to_bytes())
        chroms = {m["chrom"] for m in metadata["file_mappings"]}
        assert chroms == {"chr1", "chr2"}, chroms
    finally:
        # Best-effort cleanup of this run's prefix. Swallow errors so a cleanup
        # failure can't mask the real assertion failure from the try body.
        try:
            leftover = [
                meta["path"] for meta in obstore.list(store, prefix=prefix).collect()
            ]
            if leftover:
                obstore.delete(store, leftover)
        except Exception as exc:  # noqa: BLE001 - cleanup is best-effort
            warnings.warn(
                f"S3 cleanup failed for prefix {prefix!r}: {exc}", stacklevel=2
            )

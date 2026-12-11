"""Unit tests for the ParquetBytesIdentical content-hash check.

These avoid importing ``empiroar`` (the compiled extension may be stale on dev
hosts): the check only reads files under an ``output_path`` root, so a tiny
stand-in reader plus temp parquet/metadata files fully exercise it.
"""

from __future__ import annotations

import pathlib
from typing import Any

import polars as pl

from empiroar.testkit.core.checks.base import CheckContext
from empiroar.testkit.core.checks.parquet import ParquetBytesIdentical
from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.value_objects import CodeVersion


class _FakeReader:
    """Minimal OutputReader: only ``output_path`` is consulted by the check."""

    def __init__(self, output_path: str) -> None:
        self.output_path = output_path
        self.metadata: Any | None = None


def _write_dataset(root: pathlib.Path) -> pathlib.Path:
    root.mkdir(parents=True, exist_ok=True)
    chrom_dir = root / "chrom=chr1"
    chrom_dir.mkdir()
    pl.DataFrame({"pos": [1, 2, 3], "id": ["a", "b", "c"]}).write_parquet(
        chrom_dir / "part-0.parquet"
    )
    (root / "metadata.json").write_text('{"total_entity_count": 3}\n')
    return root


def _context(*, current: pathlib.Path, baseline: pathlib.Path | None) -> CheckContext:
    return CheckContext(
        outputs={"roar": _FakeReader(str(current))},
        baseline=_FakeReader(str(baseline)) if baseline is not None else None,
        code_version=CodeVersion(),
        env_class=EnvironmentClass(),
    )


def test_identical_trees_pass(tmp_path: pathlib.Path) -> None:
    baseline = _write_dataset(tmp_path / "baseline")
    current = _write_dataset(tmp_path / "current")

    check = ParquetBytesIdentical(output_key="roar")
    result = check.evaluate(_context(current=current, baseline=baseline))

    assert result.assessment == "success"
    assert result.consumed == ("roar",)


def test_mutated_part_file_fails(tmp_path: pathlib.Path) -> None:
    baseline = _write_dataset(tmp_path / "baseline")
    current = _write_dataset(tmp_path / "current")
    # Rewrite one part file with different data -> different bytes/hash.
    pl.DataFrame({"pos": [9, 9, 9], "id": ["x", "y", "z"]}).write_parquet(
        current / "chrom=chr1" / "part-0.parquet"
    )

    check = ParquetBytesIdentical(output_key="roar")
    result = check.evaluate(_context(current=current, baseline=baseline))

    assert result.assessment == "fail"
    assert result.details["content_hash_diffs"] == ["chrom=chr1/part-0.parquet"]


def test_metadata_json_ignored(tmp_path: pathlib.Path) -> None:
    # metadata.json carries per-run volatile fields, so it is intentionally not
    # hashed: a differing metadata.json must not fail the byte check.
    baseline = _write_dataset(tmp_path / "baseline")
    current = _write_dataset(tmp_path / "current")
    (current / "metadata.json").write_text('{"total_entity_count": 999}\n')

    check = ParquetBytesIdentical(output_key="roar")
    result = check.evaluate(_context(current=current, baseline=baseline))

    assert result.assessment == "success"


def test_missing_baseline_skips(tmp_path: pathlib.Path) -> None:
    current = _write_dataset(tmp_path / "current")

    check = ParquetBytesIdentical(output_key="roar")
    result = check.evaluate(_context(current=current, baseline=None))

    assert result.assessment == "skip"
    assert result.skip_reason == "no baseline"


def test_excluded_parquet_ignored(tmp_path: pathlib.Path) -> None:
    baseline = _write_dataset(tmp_path / "baseline")
    current = _write_dataset(tmp_path / "current")
    # A resource-profile sidecar differs but must not affect the verdict.
    pl.DataFrame({"t": [1]}).write_parquet(
        current / "resource_profile_timeseries.parquet"
    )

    check = ParquetBytesIdentical(output_key="roar")
    result = check.evaluate(_context(current=current, baseline=baseline))

    assert result.assessment == "success"

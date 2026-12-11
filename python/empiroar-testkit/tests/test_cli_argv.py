"""CLI argv and CLI-sidecar run-id recovery tests."""

from __future__ import annotations

import pytest

from empiroar.testkit.core import cli_argv
from empiroar.testkit.core.cli_argv import argv


class _CliDouble:
    def to_cli_tokens(self) -> list[str]:
        return ["--threads", "2", "sample", "--output", "path with spaces"]


def test_argv_prepends_executable_to_native_tokens_without_shell_parsing() -> None:
    assert argv("/bin/empiroar with spaces", _CliDouble()) == [
        "/bin/empiroar with spaces",
        "--threads",
        "2",
        "sample",
        "--output",
        "path with spaces",
    ]


class _CachedS3Filesystem:
    """Minimal s3fs-style directory cache shared by one filesystem client."""

    def __init__(self, files: set[str]) -> None:
        self._files = files
        self._dircache: dict[str, frozenset[str]] = {}

    def list_directory(self, path: str) -> frozenset[str]:
        return self._dircache.setdefault(path, frozenset(self._files))

    def invalidate_cache(self, path: str | None = None) -> None:
        if path is None:
            self._dircache.clear()
        else:
            self._dircache.pop(path, None)


class _CachedS3Path:
    """Path facade whose glob observes the cached listing of its filesystem client."""

    def __init__(self, path: str, fs: _CachedS3Filesystem) -> None:
        self._path = path
        self.fs = fs

    @property
    def name(self) -> str:
        return self._path.rsplit("/", maxsplit=1)[-1]

    def __truediv__(self, child: str) -> _CachedS3Path:
        return _CachedS3Path(f"{self._path}/{child}", self.fs)

    def __str__(self) -> str:
        return self._path

    def is_dir(self) -> bool:
        return True

    def glob(self, _: str) -> list[_CachedS3Path]:
        return [self / name for name in self.fs.list_directory(self._path)]


def test_wgr_run_id_added_since_refreshes_stale_s3_metadata_listing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Rust-written sidecar is invisible until s3fs invalidates its dircache."""
    first_run_id = "00000000-0000-4000-8000-000000000001"
    second_run_id = "ffffffff-ffff-4fff-8fff-ffffffffffff"
    sidecars = {f"wgr_run__{first_run_id}.jsonl"}
    filesystem = _CachedS3Filesystem(sidecars)
    root = _CachedS3Path("s3://bucket/output", filesystem)
    monkeypatch.setattr(cli_argv, "to_upath", lambda _: root)

    before = cli_argv.wgr_run_ids_in_output("s3://bucket/output")
    sidecars.add(f"wgr_run__{second_run_id}.jsonl")

    assert (
        cli_argv.wgr_run_id_added_since("s3://bucket/output", before) == second_run_id
    )


def test_wgr_run_id_from_output_refreshes_stale_s3_metadata_listing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The direct recovery fallback must also bypass an s3fs directory cache."""
    first_run_id = "00000000-0000-4000-8000-000000000001"
    second_run_id = "ffffffff-ffff-4fff-8fff-ffffffffffff"
    sidecars = {f"wgr_run__{first_run_id}.jsonl"}
    filesystem = _CachedS3Filesystem(sidecars)
    root = _CachedS3Path("s3://bucket/output", filesystem)
    monkeypatch.setattr(cli_argv, "to_upath", lambda _: root)

    cli_argv.wgr_run_ids_in_output("s3://bucket/output")
    sidecars.add(f"wgr_run__{second_run_id}.jsonl")

    assert cli_argv.wgr_run_id_from_output("s3://bucket/output") == second_run_id

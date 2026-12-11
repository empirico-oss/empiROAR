"""Regression tests: object-storage roots must survive path composition in e2e.

``pathlib.Path`` collapses the double slash in a URI authority, so
``Path("s3://bucket/storage/case__pheno/run-1") / "run-1__inputs"`` yields the
*relative local* path ``s3:/bucket/.../run-1__inputs``. The e2e cases now derive
paths from ``ctx.out_dir`` / ``reader.output_path``, both of which testkit may
hand out as ``s3://`` or ``gs://`` URIs. Every such derivation in
``empiroar.e2e`` is therefore a :class:`upath.UPath`. These tests pin the
observable contract at each seam that composes or stringifies a configured root;
none of them touch the network, because the mangling happens purely in path
arithmetic.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import polars as pl
import pytest

from empiroar.e2e.cases.pheno_assoc_grid_perf import fixtures as fixtures
from empiroar.e2e.cases.pheno_assoc_grid_perf.checks import result_partition_files
from empiroar.e2e.cases.pheno_assoc_grid_perf.invocation import grid_inputs_root
from empiroar.testkit.core.paths import to_upath


def _memory_root(label: str) -> str:
    """Return a unique root on fsspec's in-memory filesystem.

    ``memory://`` exercises the same non-local UPath code path as ``s3://`` --
    scheme-preserving joins dispatching to an fsspec backend -- with no network,
    credentials, or ``pathlib.Path`` fallback involved. A local ``pathlib``
    implementation cannot satisfy these assertions at all.
    """
    return f"memory://{label}-{uuid4().hex}"


# --------------------------------------------------------------------------
# grid_inputs_root: sibling fixture directory derivation
# --------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["s3", "gs"])
def test_grid_inputs_root_preserves_remote_scheme(scheme: str) -> None:
    """A bucket out_dir must derive a bucket sibling, not a local ``s3:`` dir.

    ``pathlib.Path("s3://bucket/storage/case__pheno/run-1").parent`` would yield
    ``s3:/bucket/storage/case__pheno`` and the join would collapse the scheme;
    the resulting ``str()`` would address a directory named ``s3:`` under the
    cwd rather than the bucket.
    """
    out_dir = f"{scheme}://bucket/storage/case__pheno/run-1"
    derived = grid_inputs_root(out_dir)
    assert str(derived) == f"{scheme}://bucket/storage/case__pheno/run-1__inputs"
    assert derived.protocol == scheme


def test_grid_inputs_root_local_yields_expected_sibling(tmp_path: Path) -> None:
    out_dir = tmp_path / "case__pheno" / "run-1"
    out_dir.mkdir(parents=True)
    derived = grid_inputs_root(out_dir)
    assert derived == tmp_path / "case__pheno" / "run-1__inputs"
    # A local UPath stays a pathlib.Path subclass so shutil/tarfile/pyarrow keep
    # working unchanged.
    assert isinstance(derived, Path)


def test_grid_inputs_root_preserves_storage_options_through_join() -> None:
    """Caller-configured storage_options must survive the parent/name join."""
    configured = to_upath("s3://bucket/storage/case__pheno/run-1", anon=True)
    derived = grid_inputs_root(configured)
    assert derived.storage_options.get("anon") is True


# --------------------------------------------------------------------------
# result_partition_files: glob over a non-local protocol
# --------------------------------------------------------------------------


def test_result_partition_files_globs_only_partition_files_over_memory() -> None:
    """The Hive-partition glob must return only result files over a non-local fs.

    A bare ``*.parquet`` rglob would also pick up a non-result parquet (for
    example a resource-profile timeseries) that lands under the output root and
    false-fail the row count. ``pathlib.Path(...).glob(...)`` on a remote
    ``output_path`` returns an empty iterator, so a ``pathlib`` implementation
    cannot satisfy this assertion at all -- the test both pins the partition
    filtering and proves the helper is non-local-capable.
    """
    root = _memory_root("pheno_assoc_out")

    partition_specs = [
        ("sample_set_id=pop1", "response_id=resp0"),
        ("sample_set_id=pop1", "response_id=resp1"),
        ("sample_set_id=pop2", "response_id=resp0"),
    ]
    expected: list[str] = []
    for set_part, resp_part in partition_specs:
        leaf = to_upath(root) / set_part / resp_part / "part-0000.parquet"
        leaf.parent.mkdir(parents=True, exist_ok=True)
        leaf.write_bytes(b"parquet-stub")
        expected.append(str(leaf))

    # Decoys a bare *.parquet rglob would wrongly catch but the partition glob
    # must not: a root-level timeseries and a nested resource-profile file.
    decoy_root = to_upath(root) / "timeseries.parquet"
    decoy_root.write_bytes(b"parquet-stub")
    decoy_nested = to_upath(root) / "resource_profile" / "series.parquet"
    decoy_nested.parent.mkdir(parents=True, exist_ok=True)
    decoy_nested.write_bytes(b"parquet-stub")

    found = result_partition_files(root)
    assert sorted(str(p) for p in found) == sorted(expected)
    assert all(p.protocol == "memory" for p in found)


def test_result_partition_files_local_root_still_returns_files(
    tmp_path: Path,
) -> None:
    """Local behaviour is unchanged: the glob returns partition files on disk."""
    root = tmp_path / "out"
    leaf = root / "sample_set_id=pop1" / "response_id=resp0" / "part-0.parquet"
    leaf.parent.mkdir(parents=True, exist_ok=True)
    leaf.write_bytes(b"x")

    found = result_partition_files(root)
    # ``result_partition_files`` returns ``list[UPath]``; a local root yields
    # PosixUPath, whose ``str()`` is the plain local path (equal to ``str(leaf)``).
    assert [str(p) for p in found] == [str(leaf)]


# --------------------------------------------------------------------------
# write_grid_trio: local path behaviour is unchanged by str(out)
# --------------------------------------------------------------------------


def test_write_grid_trio_writes_readable_parquet_locally(
    tmp_path: Path,
) -> None:
    """``pq.write_table(table, str(out))`` must not regress the local path.

    The fixtures coerce their output path to ``str(...)`` so a remote UPath
    (which is not ``os.PathLike``) can be handed to ``pyarrow.parquet.write_table``,
    which resolves a URI string to a filesystem itself. For a local UPath,
    ``str(out)`` is the plain local path string, so the local write/read must be
    unchanged.
    """
    spec = fixtures.GridSpec(n_predictors=3, n_responses=2, n_samples=50)
    inputs = fixtures.write_grid_trio(tmp_path, spec)

    predictors = pl.read_parquet(str(inputs.predictor_dir / "predictors.parquet"))
    responses = pl.read_parquet(str(inputs.response_dir / "responses.parquet"))
    covariates = pl.read_parquet(str(inputs.covariate_dir / "covariates.parquet"))

    assert predictors.height == responses.height == covariates.height == 50
    assert predictors.width == 1 + 3
    assert responses.width == 1 + 2
    assert covariates.width == 1 + 1

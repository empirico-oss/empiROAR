"""Build empiroar CLI argv from typed configs (no Dagster dependency)."""

from __future__ import annotations

import os
import stat
from typing import Protocol

from empiroar.testkit.core.paths import local_path, to_upath

_GWAS_RUN_PREFIX = "gwas_run__"
_WGR_RUN_PREFIX = "wgr_run__"


class CliConfig(Protocol):
    """A generated config that can render its canonical CLI tokens."""

    def to_cli_tokens(self) -> list[str]: ...


def argv(empiroar_bin: str, config: CliConfig) -> list[str]:
    """Prepend the executable without reparsing shell-quoted logging output."""
    return [empiroar_bin, *config.to_cli_tokens()]


def convert_run_id_from_output(out_dir: str) -> str:
    """Return a synthetic run id for a CLI convert.

    ``convert`` writes ``metadata.json`` but no per-run sidecar (unlike ``gwas``),
    so there is no persisted run id to recover. The convert ``RunRef.run_id`` is
    not consumed downstream, so a deterministic path-derived token suffices.
    """
    return f"convert_run__{to_upath(out_dir).name}"


_LD_RUN_PREFIX = "ld_run__"
_LD_CLUMP_RUN_PREFIX = "ld_clump_run__"


def ld_run_id_from_output(out_dir: str) -> str:
    """Return the run id stamped on a CLI window-LD report.

    The sidecar lives in the parent of a single parquet file
    (``{parent}/metadata/ld_run__{run_id}.jsonl``) and in the directory itself
    when the report is sharded.
    """
    path = to_upath(out_dir.rstrip("/"))
    # A sharded report can be a directory whose name ends in `.parquet`.
    # Only a real file keeps its sidecar in the parent. `stat` distinguishes
    # the two; universal_pathlib's `is_file` follows the suffix.
    try:
        is_file = stat.S_ISREG(path.stat().st_mode)
    except FileNotFoundError:
        is_file = False
    root = path.parent if is_file else path
    return _run_id_from_metadata_dir(
        str(root),
        run_prefix=_LD_RUN_PREFIX,
        tool="LD",
    )


class CliInvocationNotConfiguredError(RuntimeError):
    """Raised when ``mechanism='cli'`` is selected but empiroar bin is unset."""


def resolve_empiroar_bin(
    empiroar_bin: str | None = None,
    *,
    empiroar_defaults_bin: str | None = None,
) -> str:
    resolved = (empiroar_bin or empiroar_defaults_bin or "").strip()
    if not resolved:
        raise CliInvocationNotConfiguredError(
            "empiroar bin is required for mechanism='cli'. Set "
            "TESTKIT_EMPIROAR__BIN or EmpiroarToolResource.empiroar_bin."
        )
    path = local_path(resolved, purpose="empiroar binary")
    if not path.is_file():
        raise CliInvocationNotConfiguredError(
            f"empiroar bin does not exist or is not a file: {resolved}"
        )
    if not os.access(path, os.X_OK):
        raise CliInvocationNotConfiguredError(
            f"empiroar bin is not executable: {resolved}"
        )
    return str(path.resolve())


def ld_clump_run_ids_in_output(out_dir: str) -> frozenset[str]:
    """Snapshot the ld-clump run ids already under ``out_dir``.

    Clump shares an output root across calls the way GWAS does, so the sidecar
    written by one invocation is the diff against this snapshot, not the
    lexicographically last ``ld_clump_run__`` file.
    """
    return run_ids_in_metadata_dir(out_dir, run_prefix=_LD_CLUMP_RUN_PREFIX)


def ld_clump_run_id_added_since(out_dir: str, before: frozenset[str]) -> str:
    """Return the ld-clump run id written since the ``before`` snapshot."""
    return run_id_added_since(
        out_dir,
        run_prefix=_LD_CLUMP_RUN_PREFIX,
        tool="ld-clump",
        before=before,
    )


def gwas_run_id_from_output(out_dir: str) -> str:
    return _run_id_from_metadata_dir(
        out_dir,
        run_prefix=_GWAS_RUN_PREFIX,
        tool="GWAS",
    )


def wgr_run_id_from_output(out_dir: str) -> str:
    return _run_id_from_metadata_dir(
        out_dir,
        run_prefix=_WGR_RUN_PREFIX,
        tool="WGR",
    )


def gwas_run_ids_in_output(out_dir: str) -> frozenset[str]:
    """Snapshot the GWAS run ids already under ``out_dir`` (see :func:`run_ids_in_metadata_dir`)."""
    return run_ids_in_metadata_dir(out_dir, run_prefix=_GWAS_RUN_PREFIX)


def wgr_run_ids_in_output(out_dir: str) -> frozenset[str]:
    """Snapshot the WGR run ids already under ``out_dir`` (see :func:`run_ids_in_metadata_dir`)."""
    return run_ids_in_metadata_dir(out_dir, run_prefix=_WGR_RUN_PREFIX)


def gwas_run_id_added_since(out_dir: str, before: frozenset[str]) -> str:
    """Return the GWAS run id written since the ``before`` snapshot."""
    return run_id_added_since(
        out_dir,
        run_prefix=_GWAS_RUN_PREFIX,
        tool="GWAS",
        before=before,
    )


def wgr_run_id_added_since(out_dir: str, before: frozenset[str]) -> str:
    """Return the WGR run id written since the ``before`` snapshot."""
    return run_id_added_since(
        out_dir,
        run_prefix=_WGR_RUN_PREFIX,
        tool="WGR",
        before=before,
    )


def run_ids_in_metadata_dir(
    out_dir: str, *, run_prefix: str, refresh: bool = False
) -> frozenset[str]:
    """Return the run ids already recorded under ``<out_dir>/metadata/``.

    Snapshotting before an invocation lets the caller identify precisely which
    sidecar that invocation wrote. This matters for multi-call strategies: run
    ids are random v4 UUIDs (``RunId::generate``) unless ``--run-id`` is set, so once a
    root holds several sidecars there is no ordering that recovers the newest.
    A missing directory is not an error here - the first call into a fresh
    output root legitimately has nothing to snapshot.

    Set ``refresh`` after a CLI invocation, whose Rust object-storage client
    does not update s3fs's cached directory listing.
    """
    metadata_dir = to_upath(out_dir) / "metadata"
    if refresh:
        metadata_dir.fs.invalidate_cache(str(metadata_dir))
    if not metadata_dir.is_dir():
        return frozenset()
    return frozenset(
        path.name.removeprefix(run_prefix).removesuffix(".jsonl")
        for path in metadata_dir.glob(f"{run_prefix}*.jsonl")
    )


def run_id_added_since(
    out_dir: str,
    *,
    run_prefix: str,
    tool: str,
    before: frozenset[str],
) -> str:
    """Return the single run id that appeared under ``out_dir`` since ``before``.

    Falls back to :func:`_run_id_from_metadata_dir` when the diff is not a
    single id, which keeps a tool that reuses a caller-supplied run id (so no
    new sidecar name appears) working rather than failing the run outright.
    """
    added = (
        run_ids_in_metadata_dir(out_dir, run_prefix=run_prefix, refresh=True) - before
    )
    if len(added) == 1:
        return next(iter(added))
    return _run_id_from_metadata_dir(out_dir, run_prefix=run_prefix, tool=tool)


def _run_id_from_metadata_dir(out_dir: str, *, run_prefix: str, tool: str) -> str:
    """Recover a run id from a tool's ``metadata/`` sidecar directory.

    Both ``gwas`` and ``wgr`` write ``metadata/<prefix><run_id>.jsonl``. Run ids
    are random UUIDs, so when a root holds several sidecars this returns the
    lexicographically last one arbitrarily; prefer
    :func:`run_id_added_since` whenever the call site can snapshot beforehand.
    """
    metadata_dir = to_upath(out_dir) / "metadata"
    metadata_dir.fs.invalidate_cache(str(metadata_dir))
    if not metadata_dir.is_dir():
        raise RuntimeError(f"{tool} output missing metadata directory: {metadata_dir}")

    run_ids = sorted(
        path.name.removeprefix(run_prefix).removesuffix(".jsonl")
        for path in metadata_dir.glob(f"{run_prefix}*.jsonl")
    )
    if not run_ids:
        raise RuntimeError(f"no {tool} run metadata found under {metadata_dir}")
    return run_ids[-1]

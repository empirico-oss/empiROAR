"""Materialize framework-owned Dagster configuration files."""

from __future__ import annotations

from upath import UPath

from empiroar.testkit.core.paths import PathLike, to_upath
from empiroar.testkit.settings import (
    DAGSTER_CONFIG_CONTENT,
    DAGSTER_CONFIG_FILENAME,
    WORKSPACE_CONTENT,
    WORKSPACE_FILENAME,
)


def materialize_dagster_config(*, dagster_home: PathLike) -> UPath:
    """Create the default Dagster config unless the user already has one."""
    root = to_upath(dagster_home)
    root.mkdir(parents=True, exist_ok=True)
    target = root / DAGSTER_CONFIG_FILENAME
    if not target.is_file():
        target.write_text(DAGSTER_CONFIG_CONTENT, encoding="utf-8")
    return target


def materialize_workspace(*, cache_dir: PathLike | None = None) -> UPath:
    """Write workspace.yaml to cache if missing or stale; return path."""
    root = (
        to_upath(cache_dir)
        if cache_dir is not None
        else UPath.home() / ".empiroar_testkit"
    )
    root.mkdir(parents=True, exist_ok=True)
    target = root / WORKSPACE_FILENAME
    content = WORKSPACE_CONTENT
    if not target.is_file() or target.read_text(encoding="utf-8") != content:
        target.write_text(content, encoding="utf-8")
    return target

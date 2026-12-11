"""Dagster resource for walking-skeleton integration test scratch paths."""

from __future__ import annotations

import tempfile
from pathlib import Path

import dagster as dg


class SkeletonPathsResource(dg.ConfigurableResource):
    scratch_root: str = str(Path(tempfile.gettempdir()) / "empiroar_testkit_skeleton")

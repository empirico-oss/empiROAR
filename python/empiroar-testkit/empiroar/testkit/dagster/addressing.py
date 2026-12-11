"""Filesystem-backed OutputAddressing implementation.

Roots may be local directories or object-storage URIs (``s3://``, ``gs://``);
paths are composed with :class:`upath.UPath` so a scheme survives joins and the
``str()`` round-trip across the Dagster resource-config boundary.
"""

from __future__ import annotations

import json

import dagster as dg
from upath import UPath

from empiroar.testkit.core.interfaces import (
    OutputAddressing as OutputAddressingProtocol,
)
from empiroar.testkit.core.paths import PathLike, is_remote, to_upath
from empiroar.testkit.dagster.utils import now_iso_utc

RETAINED_MARKER = ".testkit-retained"


def asset_key_to_storage_path(asset_key: str) -> str:
    """Convert a Dagster asset key string to a collision-free path segment."""
    return asset_key.replace("/", "__")


class OutputAddressing(dg.ConfigurableResource):
    """Filesystem-backed single source of truth for output locations."""

    storage_root: str

    def locate(self, asset_key: str, run_id: str) -> str:
        return str(self._output_dir(asset_key, run_id))

    def allocate(self, asset_key: str, run_id: str) -> str:
        path = self._output_dir(asset_key, run_id)
        # Object-storage prefixes need not exist before the first object is
        # written. mkdir(parents=True) on s3:// walks up to the bucket and can
        # attempt s3:CreateBucket when the role lacks HeadBucket.
        if not is_remote(path):
            path.mkdir(parents=True, exist_ok=True)
        return str(path)

    def _output_dir(self, asset_key: str, run_id: str) -> UPath:
        asset_segment = asset_key_to_storage_path(asset_key)
        return to_upath(self.storage_root) / asset_segment / run_id


def retained_marker_path(output_path: PathLike) -> UPath:
    """Return the retention marker location for an output blob."""
    return to_upath(output_path) / RETAINED_MARKER


def mark_output_retained(output_path: PathLike) -> UPath:
    """Mark an output blob GC-exempt."""
    marker = retained_marker_path(output_path)
    marker.write_text(
        json.dumps({"retained_at": now_iso_utc()}),
        encoding="utf-8",
    )
    return marker


def is_output_retained(output_path: PathLike) -> bool:
    return retained_marker_path(output_path).is_file()


def as_output_addressing(resource: OutputAddressing) -> OutputAddressingProtocol:
    return resource

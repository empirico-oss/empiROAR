"""Lazy storage and ``metadata.json`` summary for one ROAR dataset root."""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path
from typing import cast

import empiroar.core._empiroar as _ext
from empiroar.results.filesystem import ResultStorage
from empiroar.results.records.roar import (
    RoarDatasetSummary,
    roar_dataset_summary_from_dict,
)

SUMMARY_FILE_NAME = "metadata.json"


class RoarDatasetSource:
    """Own the lazily opened storage and summary of one ROAR dataset.

    ``RoarDataset`` has three consumers that must share the same storage and
    the same cached summary: summary reads, variant reads and ``logs``. This
    collaborator owns that state so each consumer holds the source directly
    instead of receiving callables bound to the dataset.

    The summary is a dataset-level document, separate from the run envelopes
    under ``metadata/`` that the run-metadata engines read, so it has no run
    ID and no listing.

    Example:
        >>> source = RoarDatasetSource("/path/to/data.roar")  # no IO yet
        >>> summary = source.summary()  # None when metadata.json is absent
        >>> source.storage.root_prefix
    """

    def __init__(self, output_path: str) -> None:
        """Keep the dataset location without doing IO or creating credentials.

        Args:
            output_path: Local path, S3 URI or GCS URI to the ROAR root. A
                missing root is not an error here.
        """
        self.output_path = output_path
        self._summary: RoarDatasetSummary | None = None

    @cached_property
    def storage(self) -> ResultStorage:
        """Storage rooted at the dataset, opened on first access and reused.

        Raises:
            FileNotFoundError: A local dataset root does not exist.
        """
        spec = _ext.extract_filesystem_spec(self.output_path)
        if spec.scheme == _ext.Scheme.Local:
            root = Path(spec.root_prefix).absolute()
            # LocalStore canonicalizes the directory on construction. Surface
            # a missing root as FileNotFoundError so summary reads stay optional.
            root.stat()
            return ResultStorage.from_local(str(root))
        return ResultStorage.create(spec)

    def summary(self) -> RoarDatasetSummary | None:
        """Read the dataset summary, caching it once it exists.

        Returns:
            The parsed summary, or ``None`` when the dataset root or
            ``metadata.json`` does not exist. Authorization and other storage
            errors propagate rather than masquerade as an absent summary.

        Raises:
            ValueError: The JSON is malformed or is not an object.
        """
        # Only a summary that exists is cached. ``functools.cached_property``
        # would also pin ``None``, so a reader opened before ``metadata.json``
        # was written would keep treating the dataset as summary-less, and
        # variant reads would lose their file order and entity count.
        if self._summary is None:
            raw = self._read_raw()
            if raw is not None:
                self._summary = roar_dataset_summary_from_dict(raw)
        return self._summary

    def _read_raw(self) -> dict[str, object] | None:
        """Decode ``metadata.json`` without applying the summary schema."""
        try:
            storage = self.storage
            raw: object = json.loads(storage.read_output_bytes(SUMMARY_FILE_NAME))
        except FileNotFoundError:
            return None
        if not isinstance(raw, dict):
            path = storage.resolve_output_relative(SUMMARY_FILE_NAME)
            raise ValueError(f"ROAR dataset summary must be a JSON object: {path}")
        return cast(dict[str, object], raw)

"""Filesystem log engine: run-log access via the shared reader.

The engine locates a run's log with the production naming
(``{command}_run__{run_id}.log``), falling back to the legacy
``{run_id}.log`` for pre-Layer-1 fixtures. Reads and line iteration then go
through :class:`~empiroar.results.run_logs.RunLogReader`, so an accessor
streams segmented parts, the publish transition and growing local files the
same way the workflow surface does.
"""

from __future__ import annotations

from dataclasses import dataclass

from pyarrow.fs import FileSelector, FileSystem, FileType

from empiroar.results.run_logs._model import RunLogLocation
from empiroar.results.run_logs._reader import RunLogReader

# pyarrow filesystem type names that already map to a storage scheme, used
# when an engine is built from a bare pyarrow filesystem. Remote
# ``ResultStorage`` filesystems are fsspec-backed and report
# ``py::fsspec+gs``/``py::fsspec+s3`` (the ``py::fsspec+`` wrapper prefix is
# stripped before this lookup); engines built through ``ResultStorage``
# carry an explicit ``uri_prefix`` instead, which wins.
_TYPE_SCHEMES = {"gcs": "gs://", "gs": "gs://", "s3": "s3://"}


@dataclass(frozen=True, slots=True)
class FilesystemLogsEngine:
    filesystem: FileSystem
    root_path: str
    uri_prefix: str | None = None

    def _logs_dir(self) -> str:
        return f"{self.root_path}/logs"

    def list_files(self) -> list[str]:
        selector = FileSelector(self._logs_dir(), recursive=False)
        try:
            file_infos = self.filesystem.get_file_info(selector)
        except (FileNotFoundError, OSError):
            return []
        return [
            info.path
            for info in file_infos
            if info.type == FileType.File and info.base_name.endswith(".log")
        ]

    def _locate(self, run_id: str) -> str:
        """Resolve the single log file for ``run_id``.

        The production name ends in ``_run__{run_id}.log``. The legacy
        ``{run_id}.log`` name is the fallback for pre-Layer-1 fixtures. More
        than one production match is ambiguous and raises ``ValueError``
        naming the matches.
        """
        suffix = f"_run__{run_id}.log"
        matches = [path for path in self.list_files() if path.endswith(suffix)]
        if len(matches) > 1:
            raise ValueError(
                f"ambiguous run log id {run_id!r}: " + ", ".join(sorted(matches))
            )
        if matches:
            return matches[0]
        legacy = f"{self._logs_dir()}/{run_id}.log"
        if any(path.endswith(f"/{run_id}.log") for path in self.list_files()):
            return legacy
        raise FileNotFoundError(f"Log file not found: {legacy}")

    def _to_uri(self, path: str) -> str:
        """Prefix the resolved path with the storage scheme, when remote.

        The scheme comes from the ``ResultStorage`` that produced this
        engine (its ``uri_prefix``: ``gs://``/``s3://``, ``None`` for local)
        so the mapping never depends on pyarrow's ``type_name`` spelling --
        a fsspec-backed GCS/S3 filesystem reports ``py::fsspec+gs``, which an
        exact type-name table misses and which would silently treat the
        bucket path as a local file. A bare pyarrow filesystem still maps
        through ``_TYPE_SCHEMES`` (native ``gcs``/``s3`` and fsspec-wrapped
        spellings).
        """
        prefix = self.uri_prefix
        if prefix is None:
            scheme_name = self.filesystem.type_name.removeprefix("py::fsspec+")
            prefix = _TYPE_SCHEMES.get(scheme_name)
        return f"{prefix}{path}" if prefix is not None else path

    def read(self, run_id: str) -> str:
        path = self._locate(run_id)
        try:
            with self.filesystem.open_input_file(path) as f:
                return f.read().decode("utf-8")
        except (FileNotFoundError, OSError) as exc:
            raise FileNotFoundError(f"Log file not found: {path}") from exc

    def open_reader(self, run_id: str) -> RunLogReader:
        """A :class:`RunLogReader` over the located log (production name, or
        the legacy fallback), addressed by URI so Python never builds the
        naming itself."""
        return RunLogReader(RunLogLocation.from_uri(self._to_uri(self._locate(run_id))))

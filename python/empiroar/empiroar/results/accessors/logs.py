"""Logs accessor over a logs engine."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from empiroar.results.engines.protocols import LogsEngine


class LogsAccessor:
    _frozen: bool = False

    def __init__(self, engine: LogsEngine) -> None:
        self._engine = engine
        self._frozen = True

    def __setattr__(self, name: str, value: Any) -> None:
        if self._frozen:
            raise TypeError(
                "LogsAccessor is frozen; cannot set attributes after construction"
            )
        object.__setattr__(self, name, value)

    def list_files(self) -> list[str]:
        return self._engine.list_files()

    def read(self, run_id: str) -> str:
        return self._engine.read(run_id)

    def iter_lines(self, run_id: str) -> Iterator[str]:
        """The log's lines, streamed through the shared reader.

        The reader handles the segmented parts, the final publish and growing
        local files, so the accessor does not materialize the whole file.
        """
        return self._engine.open_reader(run_id).snapshot()

"""Check protocol and evaluation context (no Dagster dependency)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from empiroar.testkit.core.environment import EnvironmentClass
from empiroar.testkit.core.value_objects import CheckResult, CodeVersion


class CheckModel(BaseModel):
    model_config = ConfigDict(frozen=True)

    output_key: str

    def params_for_config(self) -> dict[str, Any]:
        """Serialize check fields that round-trip through YAML ``CheckConfig.params``."""
        return self.model_dump(exclude_none=True)

    def get_output_reader_for_key(self, ctx: CheckContext) -> OutputReader | None:
        return ctx.outputs.get(self.output_key)


@runtime_checkable
class OutputReader(Protocol):
    """Read-side empiroar output (GwasResults, WgrResults, ...).

    Only ``output_path`` is required. A reader that records run metadata also
    exposes ``metadata`` (see ``run_metadata_accessor``); ``RoarDataset`` does
    not yet, and exposes its dataset ``summary`` instead.
    """

    output_path: str


@dataclass(frozen=True, slots=True)
class CheckContext:
    outputs: Mapping[str, OutputReader]
    baseline: OutputReader | None
    code_version: CodeVersion
    env_class: EnvironmentClass


@runtime_checkable
class HasOutputKey(Protocol):
    output_key: str


@runtime_checkable
class Check(Protocol):
    @property
    def name(self) -> str: ...

    def applies_to(self, output_type: str) -> bool: ...

    def evaluate(self, ctx: CheckContext) -> CheckResult: ...

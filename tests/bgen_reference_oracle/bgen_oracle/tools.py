"""BGEN's view of the shared oracle harness.

Everything general — tool discovery, result reporting, running a command, the
skip-is-a-result discipline — lives in `tests/oracle_harness/empiroar_oracle`,
shared with the PGEN oracle. What stays here is the BGEN tool *list* and the
named accessors the BGEN cases already use.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "oracle_harness",
    ),
)

from empiroar_oracle.tools import (  # noqa: E402
    CheckResult,
    Status,
    combined_output,
    require_success,
    run,
    skipped,
)
from empiroar_oracle.tools import Toolchain as SharedToolchain  # noqa: E402

__all__ = [
    "CheckResult",
    "Status",
    "Toolchain",
    "combined_output",
    "require_success",
    "run",
    "skipped",
]

BGEN_TOOLS = (
    ("plink2", "PLINK2"),
    ("bgenix", "BGENIX"),
    ("qctool", "QCTOOL"),
)


@dataclass
class Toolchain(SharedToolchain):
    """The BGEN oracle's three tools, named rather than looked up by string."""

    @classmethod
    def discover(cls) -> "Toolchain":
        found = SharedToolchain.discover(BGEN_TOOLS)
        return cls(paths=found.paths, versions=found.versions)

    @property
    def plink2(self) -> str | None:
        return self.get("plink2")

    @property
    def bgenix(self) -> str | None:
        return self.get("bgenix")

    @property
    def qctool(self) -> str | None:
        return self.get("qctool")

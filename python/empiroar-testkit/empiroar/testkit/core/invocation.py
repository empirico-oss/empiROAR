"""Shared pyo3 invoke helpers (typed *Config + CodeVersion → RunRef)."""

from __future__ import annotations

from dataclasses import dataclass

from empiroar.core import (
    ConvertConfig,
    GwasConfig,
    LdClumpConfig,
    LdConfig,
    MetaConfig,
    MrConfig,
    PhenoAssocConfig,
    WgrConfig,
)
from empiroar.testkit.core.value_objects import CodeVersion


@dataclass(frozen=True, slots=True)
class RunRef:
    """One tool invocation's result, or the composition of several.

    ``run_id`` names a single empiroar run, which is what tools report and what
    addresses a metadata sidecar. A strategy that invokes its tool more than once
    per asset composes the calls into one ref and records them all in
    ``sub_run_ids``, because ``run_id`` alone can only name the last -- and the
    asset's metrics belong to every call it made, not to whichever ran last.
    """

    run_id: str
    output_path: str
    code_version: CodeVersion
    tool: str
    sub_run_ids: tuple[str, ...] = ()

    @property
    def tool_run_ids(self) -> tuple[str, ...]:
        """Every empiroar run this ref stands for, single-call included."""
        return self.sub_run_ids or (self.run_id,)


def invoke_convert_pyo3(
    config: ConvertConfig,
    *,
    code_version: CodeVersion,
    tool: str = "convert",
) -> RunRef:
    handle = config.run()
    return RunRef(
        run_id=handle.run_id,
        output_path=config.output.rstrip("/"),
        code_version=code_version,
        tool=tool,
    )


def invoke_wgr_pyo3(
    config: WgrConfig,
    *,
    code_version: CodeVersion,
    tool: str = "wgr",
) -> RunRef:
    handle = config.run()
    return RunRef(
        run_id=handle.run_id,
        output_path=handle.output_path,
        code_version=code_version,
        tool=tool,
    )


def invoke_gwas_pyo3(
    config: GwasConfig,
    *,
    code_version: CodeVersion,
    tool: str = "gwas",
) -> RunRef:
    handle = config.run()
    return RunRef(
        run_id=handle.run_id,
        output_path=handle.output_path,
        code_version=code_version,
        tool=tool,
    )


def invoke_meta_pyo3(
    config: MetaConfig,
    *,
    code_version: CodeVersion,
    tool: str = "meta",
) -> RunRef:
    handle = config.run()
    return RunRef(
        run_id=handle.run_id,
        output_path=handle.output_path,
        code_version=code_version,
        tool=tool,
    )


def invoke_ld_pyo3(
    config: LdConfig,
    *,
    code_version: CodeVersion,
    tool: str = "ld",
) -> RunRef:
    handle = config.run()
    return RunRef(
        run_id=handle.run_id,
        output_path=handle.output_path,
        code_version=code_version,
        tool=tool,
    )


def invoke_ld_clump_pyo3(
    config: LdClumpConfig,
    *,
    code_version: CodeVersion,
    tool: str = "ld-clump",
) -> RunRef:
    handle = config.run()
    return RunRef(
        run_id=handle.run_id,
        output_path=handle.output_path,
        code_version=code_version,
        tool=tool,
    )


def invoke_pheno_assoc_pyo3(
    config: PhenoAssocConfig,
    *,
    code_version: CodeVersion,
    tool: str = "pheno-assoc",
) -> RunRef:
    handle = config.run()
    return RunRef(
        run_id=handle.run_id,
        output_path=handle.output_path,
        code_version=code_version,
        tool=tool,
    )


def invoke_mr_pyo3(
    config: MrConfig,
    *,
    code_version: CodeVersion,
    tool: str = "experimental-mr",
) -> RunRef:
    """Invoke pairwise MR.

    ``output_path`` is the run **root**, not a table directory: a pairwise-MR run
    writes `mr_results/` and `mr_instruments/` as siblings under it plus a
    `metadata/` sidecar. Downstream readers and checks resolve a table by joining
    the emit's own subdirectory onto this, which is why the ref carries the root.

    A prototype tool -- see ``empiroar-experimental``'s crate docs. The typed
    run surface is deliberately ungated; the readers, not the run, are the
    experimental funnels.
    """
    handle = config.run()
    return RunRef(
        run_id=handle.run_id,
        output_path=handle.output_path,
        code_version=code_version,
        tool=tool,
    )

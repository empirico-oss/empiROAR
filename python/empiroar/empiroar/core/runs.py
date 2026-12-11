"""Run wrappers for the conditional-GWAS native entrypoints.

Every other tool runs through the typed surface ``config.run()``
and returns the native frozen ``RunHandle`` (see ``_empiroar.pyi``); the
conditional GWAS analyses have no generated ``Tool`` descriptor yet, so their
thin Python wrappers -- which normalize the native return shapes into typed
handles -- survive here until they do.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import empiroar.core._empiroar as _ext


@dataclass(frozen=True, slots=True)
class ConditionalRunHandle:
    """Result of :func:`run_gwas_conditional`: run id, output dir, config.

    The run envelope is
    ``{output_path}/metadata/gwas_conditional_run__{run_id}.jsonl``.
    That file is not a GWAS sidecar and is not the conditional-loci envelope.
    """

    run_id: str
    output_path: str
    config: _ext.GwasConditionalConfig
    command_kind: Literal["gwas-conditional"] = "gwas-conditional"


def run_gwas_conditional(
    config: _ext.GwasConditionalConfig,
) -> ConditionalRunHandle:
    run_id = _ext.run_gwas_conditional(config)
    return ConditionalRunHandle(
        run_id=run_id,
        output_path=config.base.output,
        config=config,
    )


@dataclass(frozen=True, slots=True)
class ConditionalLociRunHandle:
    """Result of :func:`run_gwas_conditional_loci`.

    ``output_path`` is the resolved run-artifact root
    ``{base.output_path}/conditional_loci/{label}_{pheno}_{sample_set}_{run_id}``,
    under which the hive-partitioned ``per_round/`` and ``summary/`` datasets
    live. The run-metadata JSONL lives under that same root at
    ``metadata/conditional_loci_run__{run_id}.jsonl``.
    """

    run_id: str
    output_path: str
    config: _ext.GwasConditionalLociConfig
    command_kind: Literal["gwas-conditional-loci"] = "gwas-conditional-loci"


def run_gwas_conditional_loci(
    config: _ext.GwasConditionalLociConfig,
) -> ConditionalLociRunHandle:
    run_id, run_root = _ext.run_gwas_conditional_loci(config)
    return ConditionalLociRunHandle(
        run_id=run_id,
        output_path=run_root,
        config=config,
    )

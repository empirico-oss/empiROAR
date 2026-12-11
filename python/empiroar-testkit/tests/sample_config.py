"""Minimal synthetic config builders for framework tests.

These are deliberately not copies of the downstream e2e domain logic: they use
simple synthetic slots and a single ``trait`` axis to exercise multi-call
orchestration, config-builder wiring, and per-config output allocation. The
three-population PLINK slot construction, BT/QT phenotype routing, and broad
WGR/GWAS pipeline assembly live in ``python/empiroar-e2e``; the framework suite
stays free of concrete e2e semantics.
"""

from __future__ import annotations

from collections.abc import Iterable

from empiroar.core import ConvertConfig, GwasConfig, WgrConfig

from empiroar.testkit.core.config_builders import (
    ConfigBuilderMetadata,
    ConfigBuilderNotFoundError,
    ConfigBuilderRegistry,
)
from empiroar.testkit.core.invokers import BuildContext, ensure_ending_slash
from empiroar.testkit.core.params import GwasParams


def sample_roar_path(out_dir: str) -> str:
    """Synthetic roar dataset root a convert writes and wgr/gwas read."""
    return ensure_ending_slash(f"{out_dir.rstrip('/')}/sample.roar")


def build_convert_config(*, out_dir: str, source_path: str) -> ConvertConfig:
    """One synthetic roar->roar convert config per call."""
    return ConvertConfig(
        sample_roar_path(out_dir),
        input=source_path,
        write_mode="error-if-exists",
    )


def build_wgr_config(
    *,
    roar_root: str,
    loco_root: str,
    phenotype_data: str,
    sample_set_id: str,
    trait_type: str,
) -> WgrConfig:
    """One synthetic wgr config consuming a roar dataset and a phenotype dir."""
    return WgrConfig(
        ensure_ending_slash(f"{roar_root.rstrip('/')}/sample_{sample_set_id}.roar"),
        phenotype_data,
        phenotype_data,  # covariate slot elided; reuse phenotype dir as a stable path
        ensure_ending_slash(loco_root),
        phenotype_list=f"{phenotype_data.rstrip('/')}/list.txt",
        trait_type=trait_type,
        sample_set_id=sample_set_id,
        write_mode="error-if-exists",
    )


def build_pipeline_gwas_config(
    ctx: BuildContext,
    params: GwasParams,
) -> Iterable[GwasConfig]:
    """Synthetic GWAS builder: one config reading the resolved roar + phenotype."""
    del params  # GwasParams carries only knobs the synthetic builder ignores
    yield GwasConfig(
        ctx.upstream_path("roar"),
        ctx.upstream_path("phenotype"),
        ensure_ending_slash(ctx.out_dir),
        phenotypes=["sample"],
    )


def register_sample_pipeline_gwas_config_builder(
    registry: ConfigBuilderRegistry,
) -> None:
    """Register the test-only ``sample_pipeline`` GWAS builder.

    The caller owns the target build-scoped registry.
    """
    try:
        registry.resolve_gwas("sample_pipeline")
    except ConfigBuilderNotFoundError:
        registry.register_gwas(
            "sample_pipeline",
            build_pipeline_gwas_config,
            metadata=ConfigBuilderMetadata(
                axis_defaults={},
                description="Sample pipeline GWAS builder (framework tests)",
            ),
        )

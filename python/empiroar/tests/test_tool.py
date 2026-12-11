"""Runtime behavior of the generated tool descriptors.

Covers what only runtime can show for ``Config.tool()``, ``tool_by_name``, and
the ``Tool`` pyclass: identity wiring against the generated config classes,
lookup round-trips, exact-type validation on ``output_path``, identity-keyed
equality and hashing, and runtime subscripting. The typed stub surface — the
``Tool[C, R]`` parameters, each config's ``tool()`` return type, and the
``ToolConfig`` protocol — is pinned by pyright in
``empiroar.results._typing``.
"""

from __future__ import annotations

import types

import pytest
from empiroar.core import (
    FinemapSusiexConfig,
    BurdenConfig,
    ConvertConfig,
    GrmConfig,
    GwasConfig,
    GwasFilterConfig,
    HailFilterConfig,
    KingConfig,
    LdClumpConfig,
    LdConfig,
    LdPruneConfig,
    MetaConfig,
    MrConfig,
    MulticomboConfig,
    PcaConfig,
    PhenoAssocConfig,
    ProjectionConfig,
    SampleConfig,
    SampleQcConfig,
    Tool,
    VariantFilterConfig,
    VariantQcConfig,
    WgrConfig,
    tool_by_name,
)

# The generated tools as (config class, unique tool name) pairs, mirroring
# the xtask table the extension is generated from. The names are clap's
# subcommand tokens: `pca-project` follows clap rather than the old Python
# `project` handle, and the nested `empiroar experimental mr` command is named
# by its leaf token, `mr`.
TOOLS_TABLE = [
    (GwasConfig, "gwas"),
    (WgrConfig, "wgr"),
    (MetaConfig, "meta"),
    (PcaConfig, "pca"),
    (ProjectionConfig, "pca-project"),
    (GrmConfig, "grm"),
    (KingConfig, "king"),
    (ConvertConfig, "convert"),
    (VariantQcConfig, "variant-qc"),
    (VariantFilterConfig, "variant-filter"),
    (SampleConfig, "sample"),
    (BurdenConfig, "burden"),
    (SampleQcConfig, "sample-qc"),
    (LdConfig, "ld"),
    (LdPruneConfig, "ld-prune"),
    (LdClumpConfig, "ld-clump"),
    (PhenoAssocConfig, "pheno-assoc"),
    (MrConfig, "mr"),
    (GwasFilterConfig, "gwas-filter"),
    (HailFilterConfig, "hail-filter"),
    (FinemapSusiexConfig, "finemap-susiex"),
    (MulticomboConfig, "multicombo"),
]


@pytest.mark.parametrize(("config_cls", "name"), TOOLS_TABLE)
def test_tool_binds_its_config_class(config_cls: type, name: str) -> None:
    tool = config_cls.tool()
    assert isinstance(tool, Tool)
    assert tool.name == name
    assert tool.config_type is config_cls


@pytest.mark.parametrize(("config_cls", "name"), TOOLS_TABLE)
def test_tool_by_name_round_trips_every_tool(config_cls: type, name: str) -> None:
    tool = tool_by_name(name)
    assert tool == config_cls.tool()
    assert tool.name == name
    assert tool.config_type is config_cls


def test_tool_by_name_rejects_unknown_names() -> None:
    with pytest.raises(ValueError, match="unknown empiroar tool name"):
        tool_by_name("not-a-tool")


def test_output_path_returns_the_config_output() -> None:
    tool = GwasConfig.tool()
    config = GwasConfig("genotypes.roar", "phenotypes.parquet", "gs://bucket/out")
    assert tool.output_path(config) == "gs://bucket/out"


def test_output_path_rejects_other_config_classes() -> None:
    tool = GwasConfig.tool()
    wrong = PcaConfig("genotypes.roar", "gs://bucket/pca")
    with pytest.raises(TypeError, match=r"gwas.*GwasConfig.*PcaConfig"):
        tool.output_path(wrong)


def test_output_path_rejects_non_configs() -> None:
    with pytest.raises(TypeError):
        GwasConfig.tool().output_path("not a config")


def test_readerless_tools_still_validate_and_extract() -> None:
    # Reader-less does not mean identity-less: the descriptor still knows its
    # config class and output path, so executor preflight treats every tool
    # the same way.
    tool = PcaConfig.tool()
    config = PcaConfig("genotypes.roar", "gs://bucket/pca")
    assert tool.output_path(config) == "gs://bucket/pca"
    wrong = SampleConfig("genotypes.roar", "gs://bucket/sampled")
    with pytest.raises(TypeError):
        tool.output_path(wrong)


def test_tool_equality_and_hash_follow_identity() -> None:
    assert GwasConfig.tool() == GwasConfig.tool()
    assert GwasConfig.tool() == tool_by_name("gwas")
    assert GwasConfig.tool() != LdConfig.tool()
    # The name string is not the descriptor: comparison is False, not an error.
    assert GwasConfig.tool() != "gwas"
    assert hash(GwasConfig.tool()) == hash("gwas")
    assert {GwasConfig.tool(): "value"}[tool_by_name("gwas")] == "value"


def test_tool_is_runtime_subscriptable() -> None:
    # The stub's `Tool[C, R]` must also evaluate at runtime (annotations
    # evaluated at definition time on 3.11-3.13, module-level aliases,
    # get_type_hints), so the pyclass is generic.
    two_parameters = Tool[GwasConfig, None]
    assert isinstance(two_parameters, types.GenericAlias)
    assert two_parameters.__origin__ is Tool
    assert two_parameters.__args__ == (GwasConfig, None)
    # `types.GenericAlias` is arity-permissive by design: the runtime class
    # never validates parameter count, so a three-argument subscript still
    # constructs an alias. Retained to document that the two-arity contract
    # lives in the generated stub, not the runtime class.
    three_arguments = Tool[GwasConfig, None, None]
    assert three_arguments.__args__ == (GwasConfig, None, None)


def test_tool_cannot_be_constructed_from_python() -> None:
    # Identity claims may only come from the generated constructors, which is
    # what lets the results layer bind each tool to its reader without a
    # runtime registration check.
    with pytest.raises(TypeError):
        Tool()

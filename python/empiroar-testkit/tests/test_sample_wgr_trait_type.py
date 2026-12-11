"""Framework guard: sample gridded case emits valid WGR trait types.

The synthetic ``trait`` axis in ``sample_cases.sample_gridded_case`` feeds
``WgrInvocationStrategy.build_configs``, which passes the raw axis value
straight to ``WgrConfig.trait_type``, which accepts ``binary`` and
``quantitative``. This test materializes WGR configs from the
sample gridded case the same way the Dagster component does (injecting
``axis_values`` into ``ToolExecution.config`` and resolving upstream inputs to
filesystem paths) and asserts every emitted ``trait_type`` is one WGR accepts,
so the framework fixture stays domain-neutral and run-ready.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from sample_cases import sample_gridded_case
from sample_strategies import SAMPLE_TRAIT_AXIS, WgrInvocationStrategy
from empiroar.core import WgrConfig
from empiroar.testkit.core.invokers import BuildContext, code_version_from_settings

_VALID_WGR_TRAIT_TYPES = frozenset({"binary", "quantitative"})


def test_sample_gridded_case_wgr_configs_use_valid_trait_types(tmp_path: Path) -> None:
    case = sample_gridded_case()
    expanded = case.expand_test_case()
    wgr_assets = [asset for asset in expanded.assets if asset.tool == "wgr"]
    assert wgr_assets, "sample gridded case must expand at least one wgr asset"

    roar = tmp_path / "roar"
    roar.mkdir()
    phenotype = tmp_path / "phenotype"
    phenotype.mkdir()
    source = tmp_path / "source"
    source.mkdir()
    resolved_inputs = {
        "roar": str(roar),
        "source": str(source),
        "phenotype": str(phenotype),
    }

    strategy = WgrInvocationStrategy()
    code_version = code_version_from_settings(build_profile="dev")

    trait_types: list[str] = []
    for asset in wgr_assets:
        resolved_config = {
            **dict(asset.tool_execution.config),
            "axis_values": dict(asset.axis_values),
        }
        exe = replace(
            asset.tool_execution,
            config=resolved_config,
            inputs=resolved_inputs,
        )
        ctx = BuildContext(
            exe=exe,
            out_dir=str(tmp_path / "wgr-out"),
            code_version=code_version,
        )
        configs = list(strategy.build_configs(ctx))
        assert configs, "wgr strategy must emit at least one config per asset"
        for config in configs:
            assert isinstance(config, WgrConfig)
            assert config.trait_type is not None, "wgr config must set trait_type"
            trait_types.append(config.trait_type)

    invalid = [t for t in trait_types if t not in _VALID_WGR_TRAIT_TYPES]
    assert not invalid, (
        f"sample gridded case emitted invalid WGR trait types {invalid!r}; "
        f"valid values are {sorted(_VALID_WGR_TRAIT_TYPES)}"
    )

    axis_values = {str(asset.axis_values[SAMPLE_TRAIT_AXIS]) for asset in wgr_assets}
    assert axis_values == set(trait_types), (
        "every wgr asset's trait axis value should flow straight to "
        f"WgrConfig.trait_type; got axis_values={axis_values!r} "
        f"trait_types={trait_types!r}"
    )

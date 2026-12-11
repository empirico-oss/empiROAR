"""Unit tests for invocation strategy registry and shared invoke helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from empiroar.core import (
    ConvertConfig,
    GwasConfig,
    MetaConfig,
    PhenoAssocConfig,
    WgrConfig,
)

from sample_config import (
    build_wgr_config,
    register_sample_pipeline_gwas_config_builder,
    sample_roar_path,
)
from sample_strategies import (
    SAMPLE_CONVERT_SOURCES,
    ConvertInvocationStrategy,
    GwasInvocationStrategy,
)
from empiroar.testkit.core.strategy_registry import (
    InvocationStrategyNotFoundError,
    StrategyKey,
)
from empiroar.testkit.core.config_builders import ConfigBuilderRegistry
from empiroar.testkit.core.invocation import (
    invoke_convert_pyo3,
    invoke_gwas_pyo3,
    invoke_wgr_pyo3,
)
from empiroar.testkit.core.invokers import (
    BuildContext,
    ConvertDefaultInvocationStrategy,
    GwasDefaultInvocationStrategy,
    code_version_from_settings,
    convert_config_for_invocation,
    gwas_config_for_invocation,
    meta_config_for_invocation,
    pheno_assoc_config_for_invocation,
    ensure_ending_slash,
    wgr_config_for_invocation,
)
from empiroar.testkit.core.primitives import OutputSpec, ToolExecution


def _code_version():
    return code_version_from_settings(build_profile="dev")


# The invoke helpers run every tool through the typed surface
# (``config.run()``), so each test patches ``run`` on the generated config
# class it exercises. ``autospec=True`` does not bind ``self`` for the native
# method, so the stand-in is a plain function that records the config it was
# called on.
@contextmanager
def _patched_run(config_type: type, handle: MagicMock) -> Iterator[list[Any]]:
    """Replace ``config_type.run`` with a stub returning ``handle``.

    Yields the list of configs ``run`` was invoked on, in call order.
    """
    configs: list[Any] = []

    def run(self: Any) -> MagicMock:
        configs.append(self)
        return handle

    with patch.object(config_type, "run", run):
        yield configs


@pytest.mark.usefixtures("no_ambient_settings_file")
def test_default_plugins_include_per_tool_strategies() -> None:
    """The *built-in* strategy set, with no settings file contributing to it.

    Without the fixture this resolved the repository settings file, so the
    downstream e2e provider bundle was registered too and the test silently
    asserted about "built-ins plus whatever the repository ships".
    """
    from empiroar.testkit.plugins import resolve_plugins
    from empiroar.testkit.settings import TestkitSettings

    registry = resolve_plugins(TestkitSettings()).strategies
    assert ("convert", "default") in registry
    assert ("gwas", "default") in registry
    assert ("convert", "sample") not in registry
    assert isinstance(
        registry.resolve("gwas", "default"),
        GwasDefaultInvocationStrategy,
    )


def test_strategy_module_scan_loads_example_sample() -> None:
    from empiroar.testkit.core.strategy_loader import (
        load_invocation_strategies_from_modules,
    )
    from empiroar.testkit.core.strategy_registry import InvocationStrategyRegistry
    import sample_strategies

    strategy_registry = InvocationStrategyRegistry()
    load_invocation_strategies_from_modules(
        [sample_strategies],
        registry=strategy_registry,
    )
    assert ("convert", "sample") in strategy_registry
    assert ("gwas", "sample") in strategy_registry
    assert isinstance(
        strategy_registry.resolve("convert", "sample"),
        ConvertInvocationStrategy,
    )
    convert_sample = strategy_registry.resolve("convert", "sample")
    gwas_sample = strategy_registry.resolve("gwas", "sample")
    assert convert_sample is not gwas_sample


def test_module_strategy_scan_rejects_duplicate_tool_and_variant() -> None:
    from empiroar.testkit.core.strategy_loader import (
        load_invocation_strategies_from_modules,
    )
    from empiroar.testkit.core.strategy_registry import InvocationStrategyRegistry
    import sample_strategies

    registry = InvocationStrategyRegistry()
    load_invocation_strategies_from_modules([sample_strategies], registry=registry)

    with pytest.raises(
        ValueError,
        match=r"invocation strategy \('convert', 'sample'\) is already registered",
    ):
        load_invocation_strategies_from_modules([sample_strategies], registry=registry)


def test_unknown_variant_raises() -> None:
    from empiroar.testkit.plugins import resolve_plugins
    from empiroar.testkit.settings import TestkitSettings

    with pytest.raises(
        InvocationStrategyNotFoundError,
        match=r"unknown invocation strategy \('gwas', 'no_such_name'\)",
    ):
        resolve_plugins(TestkitSettings()).strategies.resolve("gwas", "no_such_name")


def test_unknown_invocation_strategy_raises_at_build_time() -> None:
    """Unknown strategies surface when the asset is built, not at invoke time.

    ``EmpiroarInvoker.invoke`` does not resolve a strategy from a registry; the
    strategy is resolved once at build time (``plugins.strategies.resolve``) and
    threaded to ``invoke``. So an unknown ``(tool, strategy)`` pair raises the
    registry's ``InvocationStrategyNotFoundError`` at build time, before any
    tool runs.
    """
    from empiroar.testkit.core.strategy_registry import InvocationStrategyRegistry

    registry = InvocationStrategyRegistry()
    exe = ToolExecution(
        tool="gwas",
        inputs={},
        emits=(OutputSpec("gwas_results", "gwas_results"),),
        strategy="no_such_strategy",
    )
    with pytest.raises(
        InvocationStrategyNotFoundError,
        match=r"unknown invocation strategy \('gwas', 'no_such_strategy'\)",
    ):
        registry.resolve(exe.tool, exe.strategy)


def test_invoke_gwas_pyo3_returns_run_ref_from_handle() -> None:
    handle = MagicMock()
    handle.run_id = "gwas-run-1"
    handle.output_path = "/tmp/gwas-out"

    config = GwasConfig("/g", "/p", "/out", phenotypes=["y"])
    with _patched_run(GwasConfig, handle) as run_configs:
        run_ref = invoke_gwas_pyo3(config, code_version=_code_version())

    assert run_ref.run_id == "gwas-run-1"
    assert run_ref.output_path == "/tmp/gwas-out"
    assert run_ref.tool == "gwas"
    assert run_configs == [config]


def test_invoke_wgr_pyo3_returns_run_ref_from_handle() -> None:
    handle = MagicMock()
    handle.run_id = "wgr-run-1"
    handle.output_path = "/tmp/wgr-out"

    config = WgrConfig("/g", "/p", "/c", "/out", phenotypes=["y"])
    with _patched_run(WgrConfig, handle) as run_configs:
        run_ref = invoke_wgr_pyo3(config, code_version=_code_version())

    assert run_ref.run_id == "wgr-run-1"
    assert run_ref.output_path == "/tmp/wgr-out"
    assert run_configs == [config]


def test_invoke_convert_pyo3_returns_run_ref_from_handle() -> None:
    handle = MagicMock()
    handle.run_id = "convert-run-1"

    config = ConvertConfig("/out/", bed="/b.bed", bim="/b.bim", fam="/b.fam")
    with _patched_run(ConvertConfig, handle) as run_configs:
        run_ref = invoke_convert_pyo3(config, code_version=_code_version())

    assert run_ref.run_id == "convert-run-1"
    assert run_ref.output_path == "/out"
    assert run_configs == [config]


def test_default_strategy_delegates_to_shared_helper() -> None:
    handle = MagicMock()
    handle.run_id = "default-gwas"
    handle.output_path = "/tmp/out"

    config = GwasConfig("/g", "/p", "/out", phenotypes=["y"])
    exe = ToolExecution(
        tool="gwas",
        inputs={},
        emits=(OutputSpec("gwas_results", "gwas_results"),),
        config={"gwas_config": config},
    )
    strategy = GwasDefaultInvocationStrategy()
    with _patched_run(GwasConfig, handle) as run_configs:
        run_ref = strategy.invoke(exe, "/tmp/out", _code_version())

    assert run_ref.run_id == "default-gwas"
    # The strategy delegates with the *rebuilt* config (output swapped for the
    # allocated dir), not the template object.
    (called_config,) = run_configs
    assert called_config is not config
    assert called_config.output == "/tmp/out"
    assert called_config.phenotypes == ["y"]


def _sample_inputs(tmp_path: Path) -> dict[str, str]:
    """Synthetic resolved inputs for the sample strategies (no e2e slots).

    Two slots only: ``$source`` (a roar dataset the convert reads) and
    ``$phenotype`` (a phenotype dir wgr/gwas read). The three-population PLINK
    slot construction and BT/QT phenotype routing live in the e2e suite.
    """
    source = tmp_path / "source.roar"
    source.mkdir()
    phenotype = tmp_path / "phenotype"
    phenotype.mkdir()
    return {"source": str(source), "phenotype": str(phenotype)}


def test_convert_config_for_invocation_overrides_output_path(tmp_path: Path) -> None:
    template = ConvertConfig(
        "/template/",
        bed="/b.bed",
        bim="/b.bim",
        fam="/b.fam",
    )
    exe = ToolExecution(
        tool="convert",
        inputs={},
        emits=(OutputSpec("roar_dataset", "roar_dataset"),),
        config={"convert_config": template},
    )
    config = convert_config_for_invocation(exe, str(tmp_path / "allocated"))
    assert config.output == ensure_ending_slash(str(tmp_path / "allocated"))
    assert config.bed == "/b.bed"


def test_convert_config_for_invocation_carries_the_hard_call_choice(
    tmp_path: Path,
) -> None:
    template = ConvertConfig(
        "/template/",
        bgen="/cohort.bgen",
        hard_calls="probability",
        hard_call_min_probability=0.8,
        **{"from": "bgen"},
    )
    exe = ToolExecution(
        tool="convert",
        inputs={},
        emits=(OutputSpec("roar_dataset", "roar_dataset"),),
        config={"convert_config": template},
    )
    config = convert_config_for_invocation(exe, str(tmp_path / "allocated"))
    assert config.hard_calls == "probability"
    assert config.hard_call_min_probability == 0.8
    assert config.hard_call_max_dosage_distance is None


def test_default_convert_strategy_uses_allocated_output_dir(
    tmp_path: Path,
) -> None:
    handle = MagicMock()
    handle.run_id = "convert-run"

    out_dir = str(tmp_path / "allocated")
    template = ConvertConfig("/template/", bed="/b.bed", bim="/b.bim", fam="/b.fam")
    exe = ToolExecution(
        tool="convert",
        inputs={},
        emits=(OutputSpec("roar_dataset", "roar_dataset"),),
        config={"convert_config": template},
    )
    strategy = ConvertDefaultInvocationStrategy()
    with _patched_run(ConvertConfig, handle) as run_configs:
        strategy.invoke(exe, out_dir, _code_version())

    (called_config,) = run_configs
    assert called_config.output == ensure_ending_slash(out_dir)


@patch("empiroar.testkit.core.invokers.invoke_convert_pyo3")
def test_sample_convert_invokes_once_per_source(
    mock_invoke: MagicMock,
    tmp_path: Path,
) -> None:
    """The sample convert strategy fans out one pyo3 invoke per synthetic source.

    Framework coverage for the multi-config path (one ``exec_tool`` call per
    yielded config) without three-population PLINK slot routing.
    """
    from empiroar.testkit.core.invocation import RunRef

    def _fake_invoke(*_args, **_kwargs) -> RunRef:
        return RunRef(
            run_id="convert-sub",
            output_path=str(tmp_path),
            code_version=_code_version(),
            tool="convert",
        )

    mock_invoke.side_effect = _fake_invoke

    strategy = ConvertInvocationStrategy()
    exe = ToolExecution(
        tool="convert",
        inputs=_sample_inputs(tmp_path),
        emits=(OutputSpec("roar_dataset", "roar_dataset"),),
        strategy="sample",
    )
    out_dir = str(tmp_path / "out")
    strategy.invoke(exe, out_dir, _code_version())

    assert mock_invoke.call_count == len(SAMPLE_CONVERT_SOURCES)
    expected_paths = {
        ensure_ending_slash(f"{out_dir}/{source}/sample.roar")
        for source in SAMPLE_CONVERT_SOURCES
    }
    output_paths = {call.args[0].output for call in mock_invoke.call_args_list}
    assert output_paths == expected_paths
    write_modes = [call.args[0].write_mode for call in mock_invoke.call_args_list]
    assert write_modes == ["error-if-exists"] * len(SAMPLE_CONVERT_SOURCES)


def test_sample_wgr_config_uses_allocated_roar_and_loco_paths(tmp_path: Path) -> None:
    """The sample wgr config reads the resolved roar upstream and writes to loco_root.

    Framework coverage for per-config output allocation (the synthetic
    equivalent of the e2e per-pop roar-path assertion); the e2e per-population
    roar-path behavior is covered in ``test_wgr_config_uses_per_pop_roar_path``.
    """
    roar_root = str(tmp_path / "convert-out")
    phenotype = tmp_path / "phenotype"
    phenotype.mkdir()
    config = build_wgr_config(
        roar_root=roar_root,
        loco_root=str(tmp_path / "wgr-out"),
        phenotype_data=str(phenotype),
        sample_set_id="sample",
        trait_type="binary",
    )
    assert config.genetic_data == f"{roar_root}/sample_sample.roar/"
    assert config.phenotype_data == str(phenotype)
    assert config.trait_type == "binary"


@patch("empiroar.testkit.core.invokers.invoke_gwas_pyo3")
def test_sample_gwas_uses_handle_run_id(mock_invoke: MagicMock, tmp_path: Path) -> None:
    from empiroar.testkit.core.invocation import RunRef

    mock_invoke.return_value = RunRef(
        run_id="gwas-handle-id",
        output_path=str(tmp_path / "gwas"),
        code_version=_code_version(),
        tool="gwas",
    )

    strategy = GwasInvocationStrategy()
    inputs = _sample_inputs(tmp_path)
    inputs["roar"] = str(tmp_path / "resolved-roar")
    inputs["offsets"] = str(tmp_path / "resolved-offsets")
    exe = ToolExecution(
        tool="gwas",
        inputs=inputs,
        emits=(OutputSpec("gwas_results", "gwas_results"),),
        strategy="sample",
        config={
            "config_builder": "sample_pipeline",
            "axis_values": {"trait": "single"},
        },
    )
    config_builders = ConfigBuilderRegistry()
    register_sample_pipeline_gwas_config_builder(config_builders)
    run_ref = strategy.invoke(
        exe, str(tmp_path / "gwas-out"), _code_version(), config_builders
    )

    assert run_ref.run_id == "gwas-handle-id"
    mock_invoke.assert_called_once()


def test_gwas_strategy_serializes_config_builder() -> None:
    strategy = GwasInvocationStrategy(config_builder="sample_pipeline")
    exe = strategy.as_tool_execution()
    assert exe.config["config_builder"] == "sample_pipeline"


def test_sample_roar_path_has_trailing_slash() -> None:
    assert sample_roar_path("/out") == "/out/sample.roar/"
    assert sample_roar_path("/out/") == "/out/sample.roar/"


def test_core_does_not_import_cases() -> None:
    import empiroar.testkit.core.invokers as invokers_module

    source_path = Path(invokers_module.__file__).read_text(encoding="utf-8")
    assert "empiroar.testkit.cases" not in source_path


def test_strategy_key_equality() -> None:
    assert StrategyKey("gwas", "default") == StrategyKey("gwas", "default")


def test_build_context_upstream_path_raises_for_unresolved_ref() -> None:
    exe = ToolExecution(
        tool="gwas",
        inputs={"offsets": "@loco_offsets"},
        emits=(OutputSpec("gwas_results", "gwas_results"),),
        config={},
    )
    ctx = BuildContext(exe=exe, out_dir="/tmp/out", code_version=_code_version())
    with pytest.raises(ValueError, match="offsets.*unresolved"):
        ctx.upstream_path("offsets")


def test_build_context_upstream_path_raises_for_missing_input() -> None:
    exe = ToolExecution(
        tool="gwas",
        inputs={},
        emits=(OutputSpec("gwas_results", "gwas_results"),),
        config={},
    )
    ctx = BuildContext(exe=exe, out_dir="/tmp/out", code_version=_code_version())
    with pytest.raises(ValueError, match="offsets.*missing"):
        ctx.upstream_path("offsets")


def _split_top_level(body: str) -> list[str]:
    """Split a signature body on commas that separate parameters.

    A string default can itself contain a comma —
    ``regression_types="LogisticRegression,..."`` is one — and a plain
    ``body.split(",")`` turns that default into a phantom parameter per regression
    name. Only commas outside double quotes are separators.
    """
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    for ch in body:
        if ch == '"':
            in_quotes = not in_quotes
        if ch == "," and not in_quotes:
            parts.append("".join(current))
            current = []
            continue
        current.append(ch)
    parts.append("".join(current))
    return parts


def _config_field_names(cls: type) -> set[str]:
    """Readable attribute names a pyo3 config class exposes (its field list).

    pyo3 ``__init__`` reports ``(*args, **kwargs)`` to ``inspect.signature``, but
    the class ``__text_signature__`` carries the real constructor signature, so
    the authoritative field list is read from there rather than hand-maintained.
    """
    sig = cls.__text_signature__
    assert sig is not None
    body = sig.strip().strip("()")
    positional_part, _, kwargs_part = body.partition("*")
    names = [
        p.strip()
        for p in _split_top_level(positional_part)
        if p.strip() not in {"", "/"}
    ]
    names += [
        p.split("=", 1)[0].strip() for p in _split_top_level(kwargs_part) if p.strip()
    ]
    return set(names) - {"/"}


def _assert_round_trip(
    base: object,
    rebuilt: object,
    *,
    expected_output_path: str,
    field_names: set[str],
) -> None:
    """Assert ``rebuilt`` copies every field of ``base`` except ``output_path``.

    Callables are filtered out of the attribute set because the config classes
    also expose behaviour (``to_cli_str``, which serializes the config into an
    ``empiroar`` command line). Only the data attributes are fields, and it is
    still a failure here if a new *field* is missing from ``field_names``.
    """
    readable_fields = {name for name in field_names if hasattr(base, name)}
    assert readable_fields == field_names
    for name in field_names:
        if name == "output":
            assert getattr(rebuilt, name) == expected_output_path
            continue
        assert getattr(rebuilt, name) == getattr(base, name), (
            f"field {name!r} not forwarded: "
            f"rebuilt={getattr(rebuilt, name)!r} base={getattr(base, name)!r}"
        )


def test_gwas_config_for_invocation_round_trips_every_field(tmp_path: Path) -> None:
    """The rebuilt GwasConfig is a faithful copy except output_path.

    ``gwas_config_for_invocation`` swaps ``output_path`` for the allocated
    directory and must forward every other field, including the variant-QC
    knobs (``min_mac``, the per-sample-set ``*_override`` dicts,
    ``variant_list``) that the CLI argv path already carried. Iterating
    the binding's own readable attributes makes
    any dropped field fail loudly rather than silently reverting to a default.
    """
    out_dir = str(tmp_path / "allocated")
    base = GwasConfig(
        "/gen/base",
        "/pheno/base",
        "/out/base",
        covariate_data="/cov/base",
        threads=7,
        phenotypes=["phen-a", "phen-b"],
        phenotype_list="/phen/list.txt",
        block_size=12345,
        loco_root="/loco/base",
        loco_root_override={"EUR": "/loco/eur"},
        binary_correction="spa",
        firth_threshold=0.03,
        firth_sparse_mac_threshold=42,
        fet_min_cell_count=11,
        always_fisher_exact=True,
        covariate_preflight_auto_remediate=True,
        sample_set_config="/ss/config.json",
        sample_set={"EUR": "/ss/eur.txt"},
        covariates=["cov1", "cov2"],
        variant_list="/variants/list.txt",
        target_chromosomes=["chr1", "chr2"],
        trait_type="binary",
        write_mode="overwrite",
        working_dir="/work/base",
        consistent_test_type_across_sample_sets=True,
        consistent_test_type_mcc=7,
        consistent_test_type_mac=77,
        consistent_test_type_p_threshold=0.011,
        min_effective_mac_filter=3,
        max_effective_mac_filter=999,
        min_mac=5,
        max_mac=500,
        min_maf=0.001,
        max_maf=0.5,
        max_missing=0.2,
        min_mac_override={"EUR": 8},
        max_mac_override={"EUR": 400},
        min_maf_override={"EUR": 0.002},
        max_maf_override={"EUR": 0.6},
        max_missing_override={"EUR": 0.25},
        variant_list_override={"EUR": "/variants/eur.txt"},
        tags=["tag1", "tag2"],
        sample_id_column="sample_id",
        resource_profile=True,
        resource_profile_interval=13.0,
        resource_profile_output_timeseries="/rp/timeseries.parquet",
        spa_pthresh=0.022,
        fet_max_mac=7,
        fet_max_emcc=9.5,
        min_qt_samples=12,
        common_carrier_threshold=77,
        prefetch_depth=3,
        meta_min_cohort_mcc=8,
        meta_output_dir="/meta/out",
        meta_method="IVW_RE",
        meta_min_cohorts=3,
        meta_require_all_cohorts=True,
        meta_compaction_workers=5,
        variant_covariates=["var_cov1", "var_cov2"],
    )
    exe = ToolExecution(
        tool="gwas",
        inputs={},
        emits=(OutputSpec("gwas_results", "gwas_results"),),
        config={"gwas_config": base},
    )

    rebuilt = gwas_config_for_invocation(exe, out_dir)

    _assert_round_trip(
        base,
        rebuilt,
        expected_output_path=out_dir,
        field_names=_config_field_names(GwasConfig),
    )
    # Spot-check the previously-dropped variant-QC knobs explicitly.
    assert rebuilt.min_mac == 5
    assert rebuilt.variant_list == "/variants/list.txt"
    assert rebuilt.min_mac_override == {"EUR": 8}
    assert rebuilt.variant_covariates == ["var_cov1", "var_cov2"]
    # Fields a hand-written keyword list would drop.
    assert rebuilt.fet_max_mac == 7
    assert rebuilt.fet_max_emcc == 9.5
    assert rebuilt.min_qt_samples == 12
    assert rebuilt.binary_correction == "spa"
    assert rebuilt.explicit_parameters() == base.explicit_parameters()


def test_gwas_config_for_invocation_keeps_omitted_keywords_defaulted(
    tmp_path: Path,
) -> None:
    """A rebuild must not mark defaulted keywords explicit.

    Explicitness drives the parameter report's origin column and the
    inert-parameter warnings, so re-supplying every field would warn about
    every defaulted SPA knob on a Firth run.
    """
    base = GwasConfig(
        "/gen/base",
        "/pheno/base",
        "/out/base",
        binary_correction="spa",
        covariate_data="/cov/base",
        threads=3,
    )
    exe = ToolExecution(
        tool="gwas",
        inputs={},
        emits=(OutputSpec("gwas_results", "gwas_results"),),
        config={"gwas_config": base},
    )

    rebuilt = gwas_config_for_invocation(exe, str(tmp_path / "allocated"))

    assert rebuilt.explicit_parameters() == base.explicit_parameters()
    assert "firth_threshold" not in rebuilt.explicit_parameters()
    assert rebuilt.threads == 3
    assert rebuilt.binary_correction == "spa"


_REBUILDS = [
    pytest.param(
        convert_config_for_invocation,
        "convert_config",
        lambda: ConvertConfig("/out/base/", to="plink", threads=3),
        id="convert",
    ),
    pytest.param(
        wgr_config_for_invocation,
        "wgr_config",
        lambda: WgrConfig(
            "/gen", "/pheno", "/cov", "/out/base", phenotypes=["bmi"], block_size=77
        ),
        id="wgr",
    ),
    pytest.param(
        gwas_config_for_invocation,
        "gwas_config",
        lambda: GwasConfig("/gen", "/pheno", "/out/base", binary_correction="none"),
        id="gwas",
    ),
    pytest.param(
        meta_config_for_invocation,
        "meta_config",
        lambda: MetaConfig("/gwas", "/out/base", min_cohorts=3, threads=3),
        id="meta",
    ),
    pytest.param(
        pheno_assoc_config_for_invocation,
        "pheno_assoc_config",
        lambda: PhenoAssocConfig("/pred", "/resp", "/out/base/", min_samples=50),
        id="pheno-assoc",
    ),
]


@pytest.mark.parametrize(("rebuild", "key", "build"), _REBUILDS)
def test_config_rebuild_changes_only_output_and_keeps_explicitness(
    tmp_path: Path, rebuild: Any, key: str, build: Any
) -> None:
    base = build()
    exe = ToolExecution(
        tool="tool",
        inputs={},
        emits=(OutputSpec("out", "out"),),
        config={key: base},
    )

    rebuilt = rebuild(exe, str(tmp_path / "allocated"))

    expected = {**base.to_dict(), "output": rebuilt.output}
    assert rebuilt.to_dict() == expected
    assert rebuilt.output.rstrip("/") == str(tmp_path / "allocated")
    assert rebuilt.explicit_parameters() == base.explicit_parameters()


def test_convert_config_for_invocation_round_trips_every_field(tmp_path: Path) -> None:
    """The rebuilt ConvertConfig forwards every field except output_path.

    ``convert_config_for_invocation`` previously dropped ``chromosomes`` (the
    subset a concurrent convert owns) plus the reference-alignment and
    embedded-variant-QC knobs; this guards all of them against regressing.
    """
    out_dir = str(tmp_path / "allocated")
    from_kw: dict[str, object] = {"from": "plink"}
    base = ConvertConfig(
        "/template/",
        chromosomes=["chr1", "chr2"],
        # A non-default `to`, so a dropped field shows up as a value change rather
        # than silently reverting to the same "roar" default.
        to="plink",
        input="/input",
        concat_samples=["/cohort/b.roar", "/cohort/c.roar"],
        concat_outer=True,
        bed_glob="/bed/*.bed",
        bed="/b.bed",
        bim="/b.bim",
        fam="/b.fam",
        threads=3,
        write_mode="append-skip-existing",
        rows_per_batch=777,
        batches_per_file=9,
        genotype_compression="snappy",
        description="round-trip",
        backup_metadata=True,
        variant_list="/variants/list.txt",
        min_mac=2,
        max_mac=300,
        min_maf=0.003,
        max_maf=0.4,
        max_missing=0.15,
        min_hwe=1e-4,
        filter_samples="/ss/filter.txt",
        working_dir="/work",
        resource_profile=True,
        resource_profile_interval=7.0,
        resource_profile_output_timeseries="/rp/ts.parquet",
        **from_kw,
        optimize_layout=False,
        sample_set_config="/ss/config.json",
        sample_set={"EUR": "/ss/eur.txt"},
        covariate_data="/cov",
        similarity_covariates=["PC1", "PC5"],
        sample_id_column="sample_id",
        ordering_strategy="linear",
        reference="/ref",
        reference_unaligned_variants="drop",
        bim_ref_allele="a1",
        ref_from_id=True,
        embed_variant_qc=True,
        embed_variant_qc_hwe=True,
        # Every VCF knob is set to a NON-default so a dropped field shows up as a
        # value change rather than silently reverting to the same default.
        vcf="/cohort/one.vcf.gz",
        vcf_glob="/cohort/chr*.vcf.gz",
        vcf_multiallelic="first-alt-only",
        vcf_symbolic_alt="skip",
        vcf_unknown_contig="skip",
        vcf_ploidy="haploid-as-missing",
        vcf_half_call="reference",
        vcf_index_cache="read-only",
        vcf_remote_access="stage",
        vcf_read_block_size=1048576,
        vcf_reference_check=True,
        # Every BGEN knob at a NON-default too, for the same reason.
        bgen="/cohort/one.bgen",
        bgen_glob="/cohort/chr*.bgen",
        bgen_sample="/cohort/cohort.sample",
        bgen_symbolic_allele="skip",
        bgen_index_cache="read-only",
        bgen_remote_access="stage",
        bgen_read_block_size=1048576,
        bgen_bits=16,
        bgen_compression="zstd",
        pgen="/cohort/one.pgen",
        pgen_glob="/cohort/chr*.pgen",
        pgen_pvar="/cohort/one.pvar",
        pgen_psam="/cohort/one.psam",
        pgen_remote_access="stage",
        pgen_read_block_size=1048576,
        trees="/cohort/one.trees",
        trees_chroms="1,2",
        trees_allele_labelling="relabel-non-nucleotide",
        trees_alt_major_fraction=0.6,
        trees_alt_major_seed=17,
        trees_memory_ceiling_bytes=1_048_576,
        trees_reference_report="/trees-ref.tsv",
        exclude_samples="/drop.txt",
    )
    exe = ToolExecution(
        tool="convert",
        inputs={},
        emits=(OutputSpec("roar_dataset", "roar_dataset"),),
        config={"convert_config": base},
    )

    rebuilt = convert_config_for_invocation(exe, out_dir)

    _assert_round_trip(
        base,
        rebuilt,
        expected_output_path=ensure_ending_slash(out_dir),
        field_names=_config_field_names(ConvertConfig),
    )
    assert rebuilt.chromosomes == ["chr1", "chr2"]
    assert rebuilt.genotype_compression == base.genotype_compression
    assert rebuilt.reference == "/ref"
    assert rebuilt.embed_variant_qc_hwe is True
    assert rebuilt.vcf_glob == "/cohort/chr*.vcf.gz"
    assert rebuilt.vcf_multiallelic == "first-alt-only"
    assert rebuilt.vcf_remote_access == "stage"
    assert rebuilt.vcf_reference_check is True
    assert rebuilt.to == "plink"
    assert rebuilt.exclude_samples == "/drop.txt"


def test_pheno_assoc_config_for_invocation_round_trips_every_field(
    tmp_path: Path,
) -> None:
    """The rebuilt PhenoAssocConfig forwards every field except output_path.

    ``pheno_assoc_config_for_invocation`` previously dropped the correlation
    gates, ``covariate_preflight_auto_remediate``, and the resource-profile
    knobs; this guards them against regressing.
    """
    out_dir = str(tmp_path / "allocated")
    base = PhenoAssocConfig(
        "/pred/base",
        "/resp/base",
        "/out/base",
        covariate_data="/cov",
        predictors=["pred1", "pred2"],
        responses=["resp1"],
        covariates=["cov1"],
        sample_id_column="sample_id",
        sample_set_id="EUR",
        block_size=256,
        min_samples=50,
        normalize_predictors=False,
        normalize_responses=False,
        logistic_ols_fallback=False,
        covariate_preflight_auto_remediate=True,
        output_min_p=1e-6,
        correlation_gate_adjusted_p=5e-8,
        correlation_gate_unadjusted_p=1e-7,
        correlation_gate_fisher_p=1e-5,
        write_mode="overwrite",
        threads=4,
        tags=["pa-tag"],
        resource_profile=True,
        resource_profile_interval=9.0,
        resource_profile_output_timeseries="/rp/ts.parquet",
    )
    exe = ToolExecution(
        tool="pheno-assoc",
        inputs={},
        emits=(OutputSpec("pheno_assoc_results", "pheno_assoc_results"),),
        config={"pheno_assoc_config": base},
    )

    rebuilt = pheno_assoc_config_for_invocation(exe, out_dir)

    _assert_round_trip(
        base,
        rebuilt,
        expected_output_path=ensure_ending_slash(out_dir),
        field_names=_config_field_names(PhenoAssocConfig),
    )
    assert rebuilt.correlation_gate_fisher_p == 1e-5
    assert rebuilt.covariate_preflight_auto_remediate is True
    assert rebuilt.resource_profile is True


def test_code_version_from_settings_works_with_no_settings_file() -> None:
    """A core/ invoker path works under reset_settings() with no settings file.

    code_version_from_settings does not read get_settings(); it takes
    empiroar_defaults as an explicit parameter (defaulting to an empty
    EmpiroarSettings). So it works under reset_settings() with no settings
    file present.
    """
    from empiroar.testkit.settings import EmpiroarSettings, reset_settings

    reset_settings()
    cv = code_version_from_settings(empiroar_defaults=EmpiroarSettings())
    assert cv.build_profile == "dev"
    assert cv.invocation_mechanism == "pyo3"
    assert cv.commit == ""

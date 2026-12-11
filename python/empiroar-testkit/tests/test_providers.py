from __future__ import annotations

from pathlib import Path

import pytest

from sample_providers import (
    SAMPLE_OUTPUT_TYPE,
    RequiredParamCheck,
    SampleOutputReader,
)
from empiroar.testkit.core.checks.policy import DEFAULT_CHECK_TYPES
from empiroar.testkit.dagster.definitions import build_definitions
from empiroar.testkit.plugins import resolve_plugins
from empiroar.testkit.settings import (
    SETTINGS_FILE_ENV,
    TestkitSettings,
    configure_settings,
    get_settings,
    reset_settings,
)

_CASE_DOCUMENT = """
type: empiroar.testkit.dagster.TestkitComponent
attributes:
  cases:
    - name: {name}
      datasets: {{}}
      tool_executions:
        - tool: wgr
          inputs: {{}}
          emits: [loco_offsets]
      checks: {checks}
""".strip()


def _write_case_file(path: Path, *, name: str, checks: str = "[]") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_CASE_DOCUMENT.format(name=name, checks=checks), encoding="utf-8")
    return path


def test_resolve_plugins_resolves_each_provider_kind(tmp_path: Path) -> None:
    case_file = _write_case_file(tmp_path / "case.yaml", name="provider_yaml_case")
    settings = TestkitSettings.isolated(
        providers={
            "cases": ["sample_cases:sample_gridded_case"],
            "case_files": [str(case_file)],
            "strategies": ["sample_strategies"],
            "checks": ["empiroar.testkit.core.checks.correctness:PValueConcordance"],
            "gwas_config_builders": {
                "provider_pipeline": "sample_config:build_pipeline_gwas_config"
            },
            "readers": {"sample": "empiroar.results:GwasResults.from_path"},
        }
    )

    plugins = resolve_plugins(settings)

    assert [case.name for case in plugins.test_cases] == ["sample_gridded_case"]
    assert [config.name for config in plugins.case_configs] == ["provider_yaml_case"]
    assert plugins.strategies.resolve("convert", "sample")
    assert plugins.checks["PValueConcordance"]
    assert plugins.config_builders.resolve_gwas("provider_pipeline")
    assert plugins.readers["sample"]


def test_relative_case_files_resolve_from_the_settings_project_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relative ``providers.case_files`` path must not depend on the cwd.

    Paths were resolved against ``Path.cwd()``, so running with
    ``TESTKIT_SETTINGS_FILE`` pointing at a settings file in another directory
    could not find its own relative case files.
    """
    project = tmp_path / "project"
    _write_case_file(project / "cases" / "case.yaml", name="relative_yaml_case")
    settings_file = project / "testkit.settings.yaml"
    settings_file.write_text(
        "paths:\n"
        f"  root: {tmp_path / 'state'}\n"
        "providers:\n"
        "  case_files:\n"
        "    - cases/case.yaml\n",
        encoding="utf-8",
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv(SETTINGS_FILE_ENV, str(settings_file))
    reset_settings()

    settings = get_settings()
    plugins = resolve_plugins(settings)

    assert [config.name for config in plugins.case_configs] == ["relative_yaml_case"]
    built = build_definitions(settings, plugins)
    assert len(list(built.assets or [])) == 1


def test_resolve_plugins_names_setting_key_and_bad_ref() -> None:
    settings = TestkitSettings.isolated(providers={"checks": ["not_a_module:missing"]})

    with pytest.raises(ValueError, match=r"providers\.checks.*not_a_module:missing"):
        resolve_plugins(settings)


def test_resolve_plugins_rejects_provider_type_mismatch() -> None:
    settings = TestkitSettings.isolated(
        providers={"checks": ["empiroar.results:GwasResults.from_path"]}
    )

    with pytest.raises(
        ValueError, match=r"providers\.checks.*empiroar.results:GwasResults.from_path"
    ):
        resolve_plugins(settings)


def test_parameterized_check_provider_is_not_constructed_during_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A check whose required fields come from YAML params must still resolve.

    Provider resolution must not validate a check class by calling
    ``provider()``: ``RequiredParamCheck`` (required ``min_rows``, supplied
    by ``CheckConfig.params``) would raise a pydantic error before those params
    exist. Validation is a subclass test, and the parameters are checked
    by ``build_check_instance`` where they are available.
    """
    case_file = _write_case_file(
        tmp_path / "case.yaml",
        name="parameterized_check_case",
        checks=(
            "\n        - name: rows_present"
            "\n          primary_output: loco_offsets"
            "\n          check: RequiredParamCheck"
            "\n          params: {min_rows: 5}"
        ),
    )
    settings_file = tmp_path / "testkit.settings.yaml"
    settings_file.write_text(
        f"paths:\n  root: {tmp_path / 'state'}\n"
        "providers:\n"
        "  checks:\n    - sample_providers:RequiredParamCheck\n"
        f"  case_files:\n    - {case_file}\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    settings = configure_settings(settings_file=settings_file)

    plugins = resolve_plugins(settings)

    assert plugins.checks["RequiredParamCheck"] is RequiredParamCheck
    built = build_definitions(settings, plugins)
    check_names = {
        check_key.name
        for check in built.asset_checks or []
        for check_key in check.check_keys
    }
    assert "rows_present" in check_names


def test_check_provider_rejects_non_check_class() -> None:
    settings = TestkitSettings.isolated(providers={"checks": ["pathlib:Path"]})

    with pytest.raises(
        ValueError, match=r"providers\.checks provider 'pathlib:Path'.*CheckModel"
    ):
        resolve_plugins(settings)


def test_strategy_provider_rejects_non_strategy_class() -> None:
    """An unrelated class must not leak a raw AttributeError from registration.

    ``pathlib:Path`` must not fail with "type object 'PosixPath' has no attribute
    'tool_name'", which names neither the setting nor the ref.
    """
    settings = TestkitSettings.isolated(providers={"strategies": ["pathlib:Path"]})

    with pytest.raises(
        ValueError,
        match=r"providers\.strategies provider 'pathlib:Path'.*InvocationStrategy",
    ):
        resolve_plugins(settings)


def test_strategy_provider_rejects_duplicate_key_from_scan_and_explicit_ref() -> None:
    """A module scan plus an explicit ref to one of its classes is a hard error."""
    settings = TestkitSettings.isolated(
        providers={
            "strategies": [
                "sample_strategies",
                "sample_strategies:ConvertInvocationStrategy",
            ]
        }
    )

    with pytest.raises(
        ValueError,
        match=(
            r"providers\.strategies provider "
            r"'sample_strategies:ConvertInvocationStrategy'.*already registered"
        ),
    ):
        resolve_plugins(settings)


def test_config_builder_provider_rejects_wrong_call_signature() -> None:
    """``builtins:len`` is not a config builder; it would otherwise register happily."""
    settings = TestkitSettings.isolated(
        providers={"gwas_config_builders": {"bogus": "builtins:len"}}
    )

    with pytest.raises(
        ValueError,
        match=(
            r"providers\.gwas_config_builders 'bogus' provider 'builtins:len'.*"
            r"builder\(build_context, params\)"
        ),
    ):
        resolve_plugins(settings)


def test_reader_provider_rejects_product_that_is_not_an_output_reader() -> None:
    """A reader factory's product is checked, naming the output type and the ref.

    ``providers.readers`` accepts any one-argument callable because a factory's
    return type is not knowable at resolution time, so the wrapper has to
    validate what the factory produces.
    """
    settings = TestkitSettings.isolated(
        providers={"readers": {"bogus_output": "sample_providers:not_a_reader"}}
    )

    plugins = resolve_plugins(settings)

    with pytest.raises(
        TypeError,
        match=(
            r"providers\.readers 'bogus_output' provider "
            r"'sample_providers:not_a_reader'.*not an OutputReader"
        ),
    ):
        plugins.readers["bogus_output"]("/outputs/bogus")


def test_reader_provider_accepts_structural_output_reader() -> None:
    settings = TestkitSettings.isolated(
        providers={
            "readers": {SAMPLE_OUTPUT_TYPE: "sample_providers:sample_output_reader"}
        }
    )

    plugins = resolve_plugins(settings)

    reader = plugins.readers[SAMPLE_OUTPUT_TYPE]("/outputs/sample")
    assert isinstance(reader, SampleOutputReader)
    assert reader.output_path == "/outputs/sample"


def test_resolve_plugins_is_idempotent() -> None:
    settings = TestkitSettings.isolated(
        providers={
            "strategies": ["sample_strategies"],
        }
    )
    with_bundle = TestkitSettings.isolated(
        providers={"definitions": ["sample_providers:bundle_definitions"]}
    )

    first = resolve_plugins(settings)
    second = resolve_plugins(settings)
    bundle_first = resolve_plugins(with_bundle)
    bundle_second = resolve_plugins(with_bundle)

    assert tuple(first.strategies) == tuple(second.strategies)
    # A bundle ref is resolved (and its factory called) exactly once per build, so
    # two builds must agree: a provider whose second call differs from its first
    # is the nondeterminism the provider design exists to exclude.
    assert tuple(bundle_first.strategies) == tuple(bundle_second.strategies)
    assert sorted(bundle_first.checks) == sorted(bundle_second.checks)
    assert [case.name for case in bundle_first.test_cases] == [
        case.name for case in bundle_second.test_cases
    ]


def test_definitions_bundle_contributes_every_provider_kind() -> None:
    """One settings line replaces the whole per-entity enumeration."""
    settings = TestkitSettings.isolated(
        providers={"definitions": ["sample_providers:bundle_definitions"]}
    )

    plugins = resolve_plugins(settings)

    assert [case.name for case in plugins.test_cases] == ["bundle_case"]
    assert [config.name for config in plugins.case_configs] == ["bundle_yaml_case"]
    assert plugins.strategies.resolve("convert", "sample")
    assert plugins.strategies.resolve("wgr", "sample")
    assert plugins.strategies.resolve("gwas", "sample")
    assert plugins.checks["RequiredParamCheck"] is RequiredParamCheck
    assert plugins.config_builders.resolve_gwas("bundle_pipeline")
    assert plugins.readers[SAMPLE_OUTPUT_TYPE]


def test_definitions_instance_and_callable_refs_agree() -> None:
    callable_form = resolve_plugins(
        TestkitSettings.isolated(
            providers={"definitions": ["sample_providers:bundle_definitions"]}
        )
    )
    instance_form = resolve_plugins(
        TestkitSettings.isolated(
            providers={"definitions": ["sample_providers:BUNDLE_DEFINITIONS"]}
        )
    )

    assert tuple(callable_form.strategies) == tuple(instance_form.strategies)
    assert sorted(callable_form.checks) == sorted(instance_form.checks)
    assert sorted(callable_form.readers) == sorted(instance_form.readers)
    assert [case.name for case in callable_form.test_cases] == [
        case.name for case in instance_form.test_cases
    ]
    assert [config.name for config in callable_form.case_configs] == [
        config.name for config in instance_form.case_configs
    ]


def test_definitions_ref_that_is_not_a_bundle_is_rejected() -> None:
    settings = TestkitSettings.isolated(
        providers={"definitions": ["sample_providers:counting_case"]}
    )

    with pytest.raises(
        ValueError,
        match=(
            r"providers\.definitions provider 'sample_providers:counting_case' must be "
            r"a TestkitDefinitions or a zero-argument callable returning one"
        ),
    ):
        resolve_plugins(settings)


def test_bundle_case_files_resolve_from_the_bundle_module_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A distribution ships its own YAML; the settings file need not know where.

    The same shape as the ``providers.case_files`` cwd regression test: neither
    the cwd nor the settings ``project_root()`` contains the case file, so the
    only base directory that can resolve it is the bundle module's own.
    """
    project = tmp_path / "project"
    project.mkdir()
    settings_file = project / "testkit.settings.yaml"
    settings_file.write_text(
        "paths:\n"
        f"  root: {tmp_path / 'state'}\n"
        "providers:\n"
        "  definitions:\n"
        "    - sample_providers:bundle_definitions\n",
        encoding="utf-8",
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv(SETTINGS_FILE_ENV, str(settings_file))
    reset_settings()

    settings = get_settings()
    plugins = resolve_plugins(settings)

    assert [config.name for config in plugins.case_configs] == ["bundle_yaml_case"]


def test_two_bundles_colliding_on_a_check_name_name_both_refs() -> None:
    """Silent last-wins on a name key is the bug class providers exist to remove."""
    settings = TestkitSettings.isolated(
        providers={
            "definitions": [
                "sample_providers:required_param_check_definitions",
                "sample_providers:aliased_required_param_check_definitions",
            ]
        }
    )

    with pytest.raises(
        ValueError,
        match=(
            r"providers\.definitions provider "
            r"'sample_providers:aliased_required_param_check_definitions' could not be "
            r"registered: check type 'RequiredParamCheck' is already registered by "
            r"providers\.definitions provider "
            r"'sample_providers:required_param_check_definitions'"
        ),
    ):
        resolve_plugins(settings)


def test_bundle_colliding_with_an_explicit_check_ref_names_both() -> None:
    settings = TestkitSettings.isolated(
        providers={
            "definitions": ["sample_providers:required_param_check_definitions"],
            "checks": ["sample_providers:RequiredParamCheck"],
        }
    )

    with pytest.raises(
        ValueError,
        match=(
            r"providers\.checks provider 'sample_providers:RequiredParamCheck' could "
            r"not be registered: check type 'RequiredParamCheck' is already registered "
            r"by providers\.definitions provider "
            r"'sample_providers:required_param_check_definitions'"
        ),
    ):
        resolve_plugins(settings)


def test_two_bundles_colliding_on_a_strategy_key_name_both_refs() -> None:
    settings = TestkitSettings.isolated(
        providers={
            "definitions": [
                "sample_providers:convert_strategy_definitions",
                "sample_providers:bundle_definitions",
            ]
        }
    )

    with pytest.raises(
        ValueError,
        match=(
            r"providers\.definitions provider 'sample_providers:bundle_definitions' "
            r"could not be registered: invocation strategy \('convert', 'sample'\) is "
            r"already registered by providers\.definitions provider "
            r"'sample_providers:convert_strategy_definitions'"
        ),
    ):
        resolve_plugins(settings)


def test_bundle_may_shadow_a_built_in_check_and_reader() -> None:
    """Overriding a built-in default stays allowed; the provider wins.

    Only *provider vs. provider* on one name is an error. Built-in names carry no
    provenance, so the first provider to claim one takes it.
    """
    assert "PerfVsBaseline" in DEFAULT_CHECK_TYPES
    settings = TestkitSettings.isolated(
        providers={"definitions": ["sample_providers:builtin_shadowing_definitions"]}
    )

    plugins = resolve_plugins(settings)

    assert plugins.checks["PerfVsBaseline"] is RequiredParamCheck
    assert isinstance(
        plugins.readers["loco_offsets"]("/outputs/offsets"), SampleOutputReader
    )


def test_build_definitions_works_from_a_bundle_only_settings_file(
    tmp_path: Path,
) -> None:
    """The point of the change: a bundle alone satisfies the build round-trip.

    ``build_definitions`` round-trips every ``TestCase`` back through the
    string-keyed ``CaseConfig``, which is why strategy and check *names* have to
    be registered at all. A bundle registers them next to the code that owns
    them, so the settings file does not encode that dependency graph.
    """
    settings = TestkitSettings.isolated(
        paths={"root": str(tmp_path / "state")},
        providers={"definitions": ["sample_providers:bundle_definitions"]},
    )

    plugins = resolve_plugins(settings)
    built = build_definitions(settings, plugins)

    assert len(list(built.assets or [])) == 2

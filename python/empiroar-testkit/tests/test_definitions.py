"""Unit tests for declarative definition assembly."""

from __future__ import annotations

from dataclasses import replace

import importlib
import sys
from pathlib import Path

from upath import UPath
from typing import cast
from unittest.mock import MagicMock

import dagster as dg
import pytest

from sample_cases import sample_gridded_case
from sample_providers import (
    CASE_FACTORY_CALLS,
    SAMPLE_OUTPUT_TYPE,
    SampleOutputReader,
    counting_case,
    reset_provider_calls,
    sample_output_reader,
)
from empiroar.testkit.core.case_config import (
    CaseConfig,
    CheckConfig,
    ToolExecutionConfigFull,
    load_case_configs_from_paths,
)
from empiroar.testkit.dagster.definitions import build_definitions
from empiroar.testkit.dagster.io import OutputIOManager
from empiroar.testkit.dagster.resources import DatasetRegistryResource
from empiroar.testkit.dagster.runtime_config import build_testkit_runtime
from empiroar.testkit.plugins import resolve_plugins
from empiroar.testkit.core.catalog_registry import DatasetCatalogRegistry
from empiroar.testkit.core.datasets import DatasetCatalogEntry
from empiroar.testkit.core.primitives import OutputSpec, TestCase, ToolExecution
from empiroar.testkit.settings import (
    CatalogDatasetEntrySettings,
    CatalogSettings,
    TestkitSettings,
    PathsSettings,
    ReferenceSettings,
    configure_settings,
)


@pytest.fixture
def _restore_definitions_module() -> object:
    module_name = "empiroar.testkit.dagster.definitions"
    previous = sys.modules.get(module_name)
    yield
    if previous is not None:
        sys.modules[module_name] = previous
    else:
        sys.modules.pop(module_name, None)


def test_runtime_dataset_registry_uses_injected_reference_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    explicit = TestkitSettings(
        paths=PathsSettings(root=UPath(tmp_path / "explicit")),
        reference=ReferenceSettings(
            force_download=True,
            gcs_bearer_token="explicit-token",
        ),
    )
    cache_root = explicit.paths.reference_cache_dir
    assert cache_root is not None
    cached = cache_root / "v1" / "fixture" / "payload.parquet"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"stale")
    catalog = DatasetCatalogRegistry().register(
        DatasetCatalogEntry(
            alias="fixture",
            version="v1",
            source="gs://bucket/payload.parquet",
        )
    )
    store = MagicMock()
    store.head.return_value = {"path": "payload.parquet", "size": 5, "e_tag": "v1-etag"}
    store.get.return_value.bytes.return_value = b"fresh"

    runtime = build_testkit_runtime(settings=explicit, catalog=catalog)
    resource = cast(DatasetRegistryResource, runtime.resources["dataset_registry"])
    gcs_store = MagicMock(return_value=store)
    monkeypatch.setattr("empiroar.testkit.core.datasets.GCSStore", gcs_store)

    resolved = resource.resolve("fixture@v1")

    assert resolved.path.read_bytes() == b"fresh"
    credential = gcs_store.call_args.kwargs["credential_provider"]
    assert credential["token"] == "explicit-token"


def test_load_case_configs_from_paths_parses_yaml_fragment(tmp_path: Path) -> None:
    yaml_path = tmp_path / "sample_case.yaml"
    yaml_path.write_text(
        """
type: empiroar.testkit.dagster.TestkitComponent
attributes:
  cases:
    - name: sample_case
      labels: {area: gwas, case: sample_case, speed: smoke}
      description: Synthetic gridded case for framework registry tests.
      datasets: {}
      grid:
        axes:
          - name: trait_suite
            values: [bt]
            tools: [wgr, gwas]
            label: ""
          - name: fallback_regime
            values: [all-firth]
            tools: [gwas]
            label: ""
          - name: trait_count
            values: [single]
            tools: [wgr, gwas]
            label: trait
          - name: ancestry_count
            values: [single]
            tools: [wgr, gwas]
            label: ancestry
        exclude: []
      tool_executions:
        - tool: convert
          strategy: sample
        - tool: wgr
          strategy: sample
        - tool: gwas
          strategy: sample
      checks: []
""".strip(),
        encoding="utf-8",
    )
    case_configs = load_case_configs_from_paths([yaml_path], base_dir=tmp_path)
    assert len(case_configs) == 1
    assert case_configs[0].name == "sample_case"


def test_duplicate_case_names_raise_at_build_time() -> None:
    case = sample_gridded_case()
    settings = TestkitSettings()

    with pytest.raises(ValueError, match="duplicate test case names"):
        build_definitions(
            settings,
            replace(resolve_plugins(settings), test_cases=(case, case)),
        )


def test_definitions_module_defers_build_until_defs_accessed(
    monkeypatch: pytest.MonkeyPatch,
    _restore_definitions_module: object,
) -> None:
    """Importing the module must not build definitions; only ``defs`` access may.

    ``build_definitions`` lives in this same module, so the tracker cannot be
    installed before the import the way it could when the builder sat in the
    old ``registry`` package. The import half is therefore asserted structurally
    -- ``defs`` is produced only by the module ``__getattr__``, so its absence
    from ``__dict__`` is proof no build ran -- and the patch is installed after
    import purely to prove the gate reaches the builder. Do not collapse this
    into a pre-import patch; that is impossible, and re-adding a
    ``assert not build_calls`` check before the patch would be vacuous.
    """

    module_name = "empiroar.testkit.dagster.definitions"
    sys.modules.pop(module_name, None)

    module = importlib.import_module(module_name)
    assert "defs" not in module.__dict__

    build_calls: list[object] = []
    real_build = module.build_definitions

    def _track_build(*args: object) -> object:
        build_calls.append(True)
        return real_build(*args)

    monkeypatch.setattr(module, "build_definitions", _track_build)

    defs = module.defs
    assert defs is not None
    assert build_calls


def test_definitions_import_does_not_mutate_resolved_catalog(
    _restore_definitions_module: object,
) -> None:
    module_name = "empiroar.testkit.dagster.definitions"
    sys.modules.pop(module_name, None)
    plugins = resolve_plugins(TestkitSettings())
    count_before = len(plugins.test_cases)
    importlib.import_module(module_name)
    assert len(plugins.test_cases) == count_before


def test_case_config_import_loads_no_dagster() -> None:
    """Importing the YAML case model must not load any Dagster module.

    The core YAML models and file loader must remain available without importing
    the Dagster adapter layer.

    Run in a subprocess so a fresh interpreter confirms the invariant without
    purging Dagster from the test session's ``sys.modules`` (which would break
    Dagster's pydantic config-schema inference for later tests).
    """
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, empiroar.testkit.core.case_config as s; "
                "assert not any(m.startswith('dagster') for m in sys.modules), "
                "sorted(m for m in sys.modules if m.startswith('dagster'))[:5]"
            ),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"core.case_config pulled in dagster:\nstdout={result.stdout}\n"
        f"stderr={result.stderr}"
    )


def _definitions_catalog(defs: object) -> dict[tuple[str, str], DatasetCatalogEntry]:
    resource = defs.resources["dataset_registry"]  # type: ignore[attr-defined]
    return resource._registry()._catalog.as_catalog()


def test_build_definitions_validates_missing_default_ref() -> None:
    with pytest.raises(LookupError, match="missing@v1"):
        settings = TestkitSettings(
            catalog=CatalogSettings(default_input_mapping={"genetic": "missing@v1"})
        )
        build_definitions(settings, resolve_plugins(settings))


def test_build_definitions_validates_ambiguous_default_ref() -> None:
    with pytest.raises(LookupError, match="multiple versions"):
        settings = TestkitSettings(
            catalog=CatalogSettings(
                datasets=[
                    CatalogDatasetEntrySettings(
                        alias="fixture", version="v1", source="/fixture/v1"
                    ),
                    CatalogDatasetEntrySettings(
                        alias="fixture", version="v2", source="/fixture/v2"
                    ),
                ],
                default_input_mapping={"genetic": "fixture"},
            )
        )
        build_definitions(settings, resolve_plugins(settings))


def _deferred_registry_case(name: str) -> TestCase:
    return TestCase(
        name=name,
        datasets={},
        tool_executions=(
            ToolExecution(
                tool="wgr",
                inputs={"roar": "$genetic"},
                emits=(OutputSpec("loco_offsets", "loco_offsets"),),
            ),
        ),
    )


def _registry_defaults() -> TestkitSettings:
    return TestkitSettings.isolated(
        catalog=CatalogSettings(
            datasets=[
                CatalogDatasetEntrySettings(
                    alias="fixture", version="v1", source="/fixture"
                )
            ],
            default_input_mapping={"genetic": "fixture@v1"},
        )
    )


def _record_expanded_datasets(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, object]]:
    observed: list[dict[str, object]] = []
    original_expand = TestCase.expand_test_case

    def _record_expansion(case: TestCase):
        observed.append(dict(case.datasets))
        return original_expand(case)

    monkeypatch.setattr(TestCase, "expand_test_case", _record_expansion)
    return observed


def test_python_provider_empty_case_receives_settings_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _registry_defaults()
    observed = _record_expanded_datasets(monkeypatch)

    built = build_definitions(
        settings,
        replace(
            resolve_plugins(settings),
            test_cases=(_deferred_registry_case("python-deferred"),),
        ),
    )

    assert len(list(built.assets or [])) == 1
    assert observed and set(observed[0]) == {"genetic"}


def test_yaml_provider_empty_case_receives_settings_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _registry_defaults()
    yaml_path = tmp_path / "deferred.yaml"
    yaml_path.write_text(
        """
type: empiroar.testkit.dagster.TestkitComponent
attributes:
  cases:
    - name: yaml-deferred
      datasets: {}
      tool_executions:
        - tool: wgr
          inputs: {roar: $genetic}
          emits: [loco_offsets]
""".strip(),
        encoding="utf-8",
    )
    observed = _record_expanded_datasets(monkeypatch)

    plugins = replace(
        resolve_plugins(settings),
        test_cases=(),
        case_configs=tuple(
            load_case_configs_from_paths([yaml_path], base_dir=tmp_path)
        ),
    )
    built = build_definitions(settings, plugins)

    assert len(list(built.assets or [])) == 1
    assert observed and set(observed[0]) == {"genetic"}


def test_sequential_definition_builds_with_different_settings_files_do_not_leak(
    tmp_path: Path,
) -> None:
    first_settings = tmp_path / "first.settings.yaml"
    first_settings.write_text(
        "catalog:\n  datasets:\n    - alias: first\n      source: /first\n",
        encoding="utf-8",
    )
    second_settings = tmp_path / "second.settings.yaml"
    second_settings.write_text(
        "catalog:\n  datasets:\n    - alias: second\n      source: /second\n",
        encoding="utf-8",
    )

    first_settings_model = configure_settings(settings_file=first_settings)
    first = _definitions_catalog(
        build_definitions(
            first_settings_model,
            resolve_plugins(first_settings_model),
        )
    )

    second_settings_model = configure_settings(settings_file=second_settings)
    second = _definitions_catalog(
        build_definitions(
            second_settings_model,
            resolve_plugins(second_settings_model),
        )
    )

    assert set(first) == {("first", "v1")}
    assert set(second) == {("second", "v1")}


def _asset_keys(defs: dg.Definitions) -> set[dg.AssetKey]:
    """Every asset key in ``defs``.

    ``Definitions.assets`` is a union of five shapes and only ``AssetsDefinition``
    exposes ``keys``; testkit builds nothing else, so the narrowing is asserted
    rather than assumed.
    """
    keys: set[dg.AssetKey] = set()
    for asset in defs.assets or []:
        assert isinstance(asset, dg.AssetsDefinition)
        keys |= set(asset.keys)
    return keys


def test_definition_builds_from_identical_settings_are_deterministic() -> None:
    settings = TestkitSettings.model_validate(
        {
            "providers": {
                "strategies": ["sample_strategies"],
                "gwas_config_builders": {
                    "sample_pipeline": "sample_config:build_pipeline_gwas_config"
                },
            }
        }
    )
    first_plugins = resolve_plugins(settings)
    second_plugins = resolve_plugins(settings)
    case = sample_gridded_case()
    first = build_definitions(settings, replace(first_plugins, test_cases=(case,)))
    second = build_definitions(settings, replace(second_plugins, test_cases=(case,)))

    assert _asset_keys(first) == _asset_keys(second)
    assert {
        check_key.name
        for check in first.asset_checks or []
        for check_key in check.check_keys
    } == {
        check_key.name
        for check in second.asset_checks or []
        for check_key in check.check_keys
    }
    for execution in case.tool_executions:
        assert type(
            first_plugins.strategies.resolve(execution.tool, execution.strategy)
        ) is type(second_plugins.strategies.resolve(execution.tool, execution.strategy))


def test_build_definitions_threads_supplied_plugins_into_runtime(
    tmp_path: Path,
) -> None:
    """A reader supplied only through the explicit container must reach the IO manager.

    ``build_definitions`` must pass its ``plugins`` argument to
    ``build_testkit_runtime``; omitting it makes the runtime resolve a second
    container from settings. Assets and checks would then use the caller's
    readers while ``OutputIOManager`` used the other container's, and a
    provider-supplied reader would fail at output load time.
    """
    settings = TestkitSettings(paths=PathsSettings(root=UPath(tmp_path / "state")))
    plugins = replace(
        resolve_plugins(settings),
        test_cases=(counting_case(),),
        readers={
            **resolve_plugins(settings).readers,
            SAMPLE_OUTPUT_TYPE: sample_output_reader,
        },
    )

    built = build_definitions(settings, plugins)

    resources = built.resources
    assert resources is not None
    output_io = cast(OutputIOManager, resources["output_io"])
    reader = output_io.reader_for(SAMPLE_OUTPUT_TYPE, "/outputs/sample")
    assert isinstance(reader, SampleOutputReader)
    assert reader.output_path == "/outputs/sample"


def test_build_definitions_invokes_each_provider_factory_once(tmp_path: Path) -> None:
    """One build resolves providers once; a second container ran every factory twice."""
    settings = TestkitSettings.model_validate(
        {
            "paths": {"root": str(tmp_path / "state")},
            "providers": {"cases": ["sample_providers:counting_case"]},
        }
    )
    reset_provider_calls()

    plugins = resolve_plugins(settings)
    assert CASE_FACTORY_CALLS == ["counting_case"]

    build_definitions(settings, plugins)

    assert CASE_FACTORY_CALLS == ["counting_case"]


def test_build_definitions_validates_case_config_checks(tmp_path: Path) -> None:
    """Check names in a caller-supplied container are validated before the build.

    The same shared validation runs inside ``resolve_plugins`` (and therefore
    ``testkit settings validate``), so a typo cannot reach materialization from
    any entry point.
    """
    settings = TestkitSettings(paths=PathsSettings(root=UPath(tmp_path / "state")))
    case_config = CaseConfig(
        name="unknown_check_case",
        tool_executions=[
            ToolExecutionConfigFull(tool="wgr", inputs={}, emits=["loco_offsets"])
        ],
        checks=[
            CheckConfig(
                name="typo",
                check="MisspelledCheck",
                primary_output="loco_offsets",
            )
        ],
    )
    plugins = replace(
        resolve_plugins(settings), test_cases=(), case_configs=(case_config,)
    )

    with pytest.raises(
        ValueError,
        match=r"case 'unknown_check_case'.*unknown check type 'MisspelledCheck'",
    ):
        build_definitions(settings, plugins)

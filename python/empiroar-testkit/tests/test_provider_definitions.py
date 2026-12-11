"""``TestkitDefinitions`` normalization, validation, merging, and layering.

The bundle validates its own contents at construction, in the provider module the
author controls, so a wrong entry names itself instead of failing later inside a
definitions build. These tests pin each accepted shape, each rejection, and the
layering rule that keeps the bundle importable without Dagster.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
import sys
from typing import cast

import pytest
from upath import UPath

from sample_cases import sample_gridded_case
from sample_providers import (
    SAMPLE_OUTPUT_TYPE,
    NotAStrategy,
    RequiredParamCheck,
    SampleOutputReader,
    counting_case,
    counting_gwas_config_builder,
    not_a_reader,
    sample_output_reader,
)
from sample_strategies import (
    ConvertInvocationStrategy,
    WgrInvocationStrategy,
)
from empiroar.testkit.core.checks.correctness import PValueConcordance
from empiroar.testkit.core.config_builders import (
    ConfigBuilderMetadata,
    RegisteredConfigBuilder,
)
from empiroar.testkit.core.readers import ReaderFactory
from empiroar.testkit.provider import TestkitDefinitions

# ``SampleOutputReader`` is a frozen dataclass, and ``OutputReader`` declares
# writable attributes, so a type checker rejects the factory's return type even
# though the runtime isinstance check (which is what the wrapper performs) passes.
_SAMPLE_READER = cast(ReaderFactory, sample_output_reader)

_PROVIDER_MODULE = (
    pathlib.Path(__file__).resolve().parents[1] / "empiroar" / "testkit" / "provider.py"
)


def test_empty_bundle_normalizes_every_field_to_an_empty_container() -> None:
    definitions = TestkitDefinitions()

    assert definitions.cases == ()
    assert definitions.case_files == ()
    assert definitions.strategies == ()
    assert dict(definitions.checks) == {}
    assert dict(definitions.gwas_config_builders) == {}
    assert dict(definitions.readers) == {}


def test_cases_normalize_to_a_tuple() -> None:
    definitions = TestkitDefinitions(
        cases=[counting_case(), sample_gridded_case()],
    )

    assert isinstance(definitions.cases, tuple)
    assert [case.name for case in definitions.cases] == [
        "counting_case",
        "sample_gridded_case",
    ]


def test_case_files_normalize_to_unresolved_upaths() -> None:
    """Relative entries stay relative: the resolver owns the base directory."""
    definitions = TestkitDefinitions(
        case_files=["cases/relative.yaml", pathlib.Path("/absolute/case.yaml")],
    )

    assert all(isinstance(path, UPath) for path in definitions.case_files)
    assert [str(path) for path in definitions.case_files] == [
        "cases/relative.yaml",
        "/absolute/case.yaml",
    ]


def test_strategies_accept_classes_and_instances() -> None:
    """A class is constructed once; an instance is passed through unchanged."""
    instance = WgrInvocationStrategy()

    definitions = TestkitDefinitions(strategies=[ConvertInvocationStrategy, instance])

    assert isinstance(definitions.strategies[0], ConvertInvocationStrategy)
    assert definitions.strategies[1] is instance


def test_checks_iterable_form_keys_by_class_name() -> None:
    definitions = TestkitDefinitions(checks=[PValueConcordance, RequiredParamCheck])

    assert dict(definitions.checks) == {
        "PValueConcordance": PValueConcordance,
        "RequiredParamCheck": RequiredParamCheck,
    }


def test_checks_mapping_form_honors_the_explicit_key() -> None:
    definitions = TestkitDefinitions(checks={"aliased_rows": RequiredParamCheck})

    assert dict(definitions.checks) == {"aliased_rows": RequiredParamCheck}


def test_parameterized_check_is_accepted_without_being_constructed() -> None:
    """``RequiredParamCheck()`` raises; accepting it proves nothing constructed it.

    Its ``min_rows`` field is supplied by the YAML ``CheckConfig.params``, which
    do not exist at provider-declaration time. ``build_check_instance`` validates
    the parameters later, where they are available.
    """
    with pytest.raises(Exception):
        RequiredParamCheck()  # type: ignore[call-arg]

    definitions = TestkitDefinitions(checks=[RequiredParamCheck])

    assert definitions.checks["RequiredParamCheck"] is RequiredParamCheck


def test_gwas_config_builder_callable_is_wrapped_in_a_registered_builder() -> None:
    definitions = TestkitDefinitions(
        gwas_config_builders={"bundle_pipeline": counting_gwas_config_builder},
    )

    registered = definitions.gwas_config_builders["bundle_pipeline"]
    assert registered.name == "bundle_pipeline"
    assert registered.tool == "gwas"
    assert registered.builder is counting_gwas_config_builder
    assert registered.metadata == ConfigBuilderMetadata()


def test_registered_config_builder_metadata_survives_normalization() -> None:
    """Registered builders preserve metadata a ``module:attr`` ref cannot express."""
    metadata = ConfigBuilderMetadata(
        axis_defaults={"trait": "bt"},
        description="bundle-supplied",
    )
    definitions = TestkitDefinitions(
        gwas_config_builders={
            "bundle_pipeline": RegisteredConfigBuilder(
                name="bundle_pipeline",
                tool="gwas",
                builder=counting_gwas_config_builder,
                metadata=metadata,
            )
        },
    )

    assert definitions.gwas_config_builders["bundle_pipeline"].metadata is metadata


def test_registered_config_builder_name_must_match_its_mapping_key() -> None:
    with pytest.raises(
        ValueError,
        match=(
            r"TestkitDefinitions\.gwas_config_builders entry 'mapping_key' has name "
            r"'builder_name'"
        ),
    ):
        TestkitDefinitions(
            gwas_config_builders={
                "mapping_key": RegisteredConfigBuilder(
                    name="builder_name",
                    tool="gwas",
                    builder=counting_gwas_config_builder,
                )
            },
        )


def test_registered_config_builder_must_declare_the_gwas_tool() -> None:
    with pytest.raises(
        ValueError,
        match=r"TestkitDefinitions\.gwas_config_builders entry 'wrong_tool' has tool",
    ):
        TestkitDefinitions(
            gwas_config_builders={
                "wrong_tool": RegisteredConfigBuilder(
                    name="wrong_tool",
                    tool="wgr",
                    builder=counting_gwas_config_builder,
                )
            },
        )


def test_readers_are_wrapped_so_the_product_is_type_checked() -> None:
    definitions = TestkitDefinitions(readers={SAMPLE_OUTPUT_TYPE: _SAMPLE_READER})

    reader = definitions.readers[SAMPLE_OUTPUT_TYPE]("/outputs/sample")
    assert isinstance(reader, SampleOutputReader)
    assert reader.output_path == "/outputs/sample"


def test_reader_product_that_is_not_an_output_reader_fails_at_call_time() -> None:
    """The product check is deferred: a factory's return type is unknowable here."""
    definitions = TestkitDefinitions(
        readers={"bogus_output": cast(ReaderFactory, not_a_reader)}
    )

    with pytest.raises(
        TypeError,
        match=(
            r"TestkitDefinitions\.readers entry 'bogus_output' produced .*"
            r"not an OutputReader"
        ),
    ):
        definitions.readers["bogus_output"]("/outputs/bogus")


def test_checks_reject_a_class_that_is_not_a_check_model() -> None:
    with pytest.raises(
        ValueError,
        match=r"TestkitDefinitions\.checks entry 0 must be a CheckModel subclass",
    ):
        TestkitDefinitions(checks=[pathlib.Path])  # type: ignore[list-item]


def test_strategies_reject_a_class_that_is_not_an_invocation_strategy() -> None:
    with pytest.raises(
        ValueError,
        match=(
            r"TestkitDefinitions\.strategies entry 0 must be an InvocationStrategy "
            r"subclass"
        ),
    ):
        TestkitDefinitions(strategies=[NotAStrategy])  # type: ignore[list-item]


def test_gwas_config_builders_reject_a_wrong_call_signature() -> None:
    """``builtins:len`` has the wrong arity; it would otherwise register happily."""
    with pytest.raises(
        ValueError,
        match=(
            r"TestkitDefinitions\.gwas_config_builders entry 'bogus' must be callable "
            r"as builder\(build_context, params\)"
        ),
    ):
        TestkitDefinitions(gwas_config_builders={"bogus": len})  # type: ignore[dict-item]


def test_duplicate_case_names_inside_one_bundle_are_rejected() -> None:
    with pytest.raises(
        ValueError,
        match=(
            r"TestkitDefinitions\.cases duplicate test case names: "
            r"'sample_gridded_case'"
        ),
    ):
        TestkitDefinitions(cases=[sample_gridded_case(), sample_gridded_case()])


def test_duplicate_strategy_keys_inside_one_bundle_are_rejected() -> None:
    with pytest.raises(
        ValueError,
        match=(
            r"TestkitDefinitions\.strategies duplicate invocation strategy keys: "
            r"\('convert', 'sample'\)"
        ),
    ):
        TestkitDefinitions(
            strategies=[ConvertInvocationStrategy, ConvertInvocationStrategy()],
        )


def test_duplicate_check_name_in_the_iterable_form_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match=(
            r"TestkitDefinitions\.checks entry 1 registers check type "
            r"'RequiredParamCheck' a second time"
        ),
    ):
        TestkitDefinitions(checks=[RequiredParamCheck, RequiredParamCheck])


def test_merge_composes_sub_bundles() -> None:
    first = TestkitDefinitions(
        cases=[counting_case()],
        strategies=[ConvertInvocationStrategy],
        checks=[PValueConcordance],
        gwas_config_builders={"first": counting_gwas_config_builder},
        readers={SAMPLE_OUTPUT_TYPE: _SAMPLE_READER},
    )
    second = TestkitDefinitions(
        cases=[sample_gridded_case()],
        strategies=[WgrInvocationStrategy],
        checks=[RequiredParamCheck],
        gwas_config_builders={"second": counting_gwas_config_builder},
        case_files=["cases/second.yaml"],
    )

    merged = first.merge(second)

    assert [case.name for case in merged.cases] == [
        "counting_case",
        "sample_gridded_case",
    ]
    assert len(merged.strategies) == 2
    assert sorted(merged.checks) == ["PValueConcordance", "RequiredParamCheck"]
    assert sorted(merged.gwas_config_builders) == ["first", "second"]
    assert sorted(merged.readers) == [SAMPLE_OUTPUT_TYPE]
    assert [str(path) for path in merged.case_files] == ["cases/second.yaml"]


@pytest.mark.parametrize(
    ("kind", "kwargs"),
    [
        ("check type", {"checks": [PValueConcordance]}),
        ("case name", {"cases": [counting_case()]}),
        ("invocation strategy key", {"strategies": [ConvertInvocationStrategy]}),
        (
            "gwas config builder",
            {"gwas_config_builders": {"shared": counting_gwas_config_builder}},
        ),
        ("reader output type", {"readers": {SAMPLE_OUTPUT_TYPE: _SAMPLE_READER}}),
    ],
)
def test_merge_rejects_a_key_provided_by_two_bundles(
    kind: str, kwargs: dict[str, object]
) -> None:
    bundle = TestkitDefinitions(**kwargs)  # type: ignore[arg-type]

    with pytest.raises(
        ValueError, match=rf"TestkitDefinitions\.merge: {kind} .*more than one bundle"
    ):
        bundle.merge(TestkitDefinitions(**kwargs))  # type: ignore[arg-type]


def test_provider_module_does_not_import_dagster() -> None:
    """Layering: ``plugins.py`` imports this module, so Dagster must stay out.

    Checked in a subprocess rather than in-process: another test in the same
    session may already have imported Dagster, which would make an in-process
    ``sys.modules`` assertion vacuous.
    """
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "import empiroar.testkit.provider  # noqa: F401\n"
            "loaded = sorted(m for m in sys.modules if m.split('.')[0] == 'dagster')\n"
            "print(loaded)\n"
            "raise SystemExit(1 if loaded else 0)\n",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, (
        "importing empiroar.testkit.provider loaded dagster: "
        f"{completed.stdout}{completed.stderr}"
    )


def test_provider_module_imports_only_the_core_layer() -> None:
    """A ``settings``, ``plugins``, or ``dagster`` import here would violate layering."""
    forbidden = (
        "empiroar.testkit.settings",
        "empiroar.testkit.plugins",
        "empiroar.testkit.dagster",
    )
    tree = ast.parse(
        _PROVIDER_MODULE.read_text(encoding="utf-8"), filename=str(_PROVIDER_MODULE)
    )
    offenders: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == "dagster" or module.startswith("dagster."):
                offenders.append(f"line {node.lineno}: from {module} import ...")
            if any(
                module == name or module.startswith(f"{name}.") for name in forbidden
            ):
                offenders.append(f"line {node.lineno}: from {module} import ...")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "dagster" or alias.name.startswith("dagster."):
                    offenders.append(f"line {node.lineno}: import {alias.name}")
                if any(
                    alias.name == name or alias.name.startswith(f"{name}.")
                    for name in forbidden
                ):
                    offenders.append(f"line {node.lineno}: import {alias.name}")

    assert offenders == [], (
        "provider.py must import from empiroar.testkit.core only:\n"
        + "\n".join(offenders)
    )

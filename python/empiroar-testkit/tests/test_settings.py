"""Unit tests for centralized TestkitSettings."""

from __future__ import annotations

import json
import os
from pathlib import Path

from upath import UPath

import pytest
import yaml

from empiroar.testkit.dagster.reporting_models import CatalogCase
from empiroar.testkit.dagster.selection import dagster_select_from_cases
from empiroar.testkit.core.datasets import DatasetCatalogEntry
from empiroar.testkit.core.dataset_identity import dataset_env_var
from empiroar.testkit.settings import (
    CatalogDatasetEntrySettings,
    CatalogSettings,
    EmpiroarSettings,
    PathsSettings,
    ReferenceSettings,
    SETTINGS_FILE_ENV,
    TestkitSettings,
    configure_settings,
    reset_settings,
    resolve_settings_file,
    settings_as_env,
    settings_reference,
    settings_with_provenance,
    starter_settings_yaml,
)
from pydantic import BaseModel, ValidationError
from empiroar.testkit.cli.app import (
    SettingsShowCommand,
    SettingsValidateCommand,
    SettingsInitCommand,
    run_cli,
)


def test_path_derivation_from_root_only() -> None:
    settings = TestkitSettings(paths=PathsSettings(root=UPath("/tmp/testkit-root")))
    assert settings.paths.storage_root == Path("/tmp/testkit-root/storage")
    assert settings.paths.history_store_root == Path("/tmp/testkit-root/history_store")
    assert settings.paths.reference_cache_dir == Path(
        "/tmp/testkit-root/reference_cache"
    )
    assert "storage_root" not in settings.paths.model_fields_set


def test_explicit_child_paths_not_rederived() -> None:
    settings = TestkitSettings(
        paths=PathsSettings(
            root=UPath("/tmp/root"),
            storage_root=UPath("/tmp/custom-storage"),
        )
    )
    assert settings.paths.storage_root == Path("/tmp/custom-storage")
    assert "storage_root" in settings.paths.model_fields_set
    assert settings.paths.history_store_root == Path("/tmp/root/history_store")


def test_resolution_order_cli_overrides_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    yaml_file = tmp_path / "testkit.settings.yaml"
    yaml_file.write_text(
        yaml.safe_dump(
            {
                "paths": {"root": str(tmp_path / "from-yaml")},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("TESTKIT_PATHS__ROOT", str(tmp_path / "from-env"))
    configure_settings(settings_file=yaml_file)
    overridden = configure_settings(
        settings=TestkitSettings(paths=PathsSettings(root=UPath(tmp_path / "from-cli")))
    )
    assert overridden.paths.root == tmp_path / "from-cli"


def test_resolution_order_env_overrides_yaml(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An environment variable outranks the same key in the settings file.

    Pinned because CI reads the committed ``testkit.settings.yaml`` and
    overrides the invocation mechanism, binary, and build profile per job
    through ``TESTKIT_EMPIROAR__*``. When the file outranked the environment
    those overrides were dropped silently for exactly the keys the file set,
    so the CI job ran the in-process mechanism while reporting success.
    """
    yaml_file = tmp_path / "testkit.settings.yaml"
    yaml_file.write_text(
        yaml.safe_dump(
            {
                "paths": {"root": str(tmp_path / "from-yaml")},
                "empiroar": {
                    "mechanism": "pyo3",
                    "bin": None,
                    "build_profile": "dev",
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("TESTKIT_PATHS__ROOT", str(tmp_path / "from-env"))
    monkeypatch.setenv("TESTKIT_EMPIROAR__MECHANISM", "cli")
    monkeypatch.setenv("TESTKIT_EMPIROAR__BIN", "/opt/empiroar/bin/empiroar")
    monkeypatch.setenv("TESTKIT_EMPIROAR__BUILD_PROFILE", "ci")

    settings = configure_settings(settings_file=yaml_file)

    assert settings.paths.root == tmp_path / "from-env"
    assert settings.empiroar.mechanism == "cli"
    assert settings.empiroar.bin == "/opt/empiroar/bin/empiroar"
    assert settings.empiroar.build_profile == "ci"


def test_resolution_order_yaml_used_when_env_unset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Demoting the file below the environment must not stop it being read."""
    yaml_file = tmp_path / "testkit.settings.yaml"
    yaml_file.write_text(
        yaml.safe_dump(
            {
                "paths": {"root": str(tmp_path / "from-yaml")},
                "empiroar": {"mechanism": "cli", "build_profile": "release"},
            }
        ),
        encoding="utf-8",
    )
    for name in (
        "TESTKIT_PATHS__ROOT",
        "TESTKIT_EMPIROAR__MECHANISM",
        "TESTKIT_EMPIROAR__BUILD_PROFILE",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = configure_settings(settings_file=yaml_file)

    assert settings.paths.root == tmp_path / "from-yaml"
    assert settings.empiroar.mechanism == "cli"
    assert settings.empiroar.build_profile == "release"


def test_settings_discovery_cli_path(tmp_path: Path) -> None:
    candidate = tmp_path / "custom.settings.yaml"
    assert resolve_settings_file(cli_path=candidate) == candidate


def test_settings_discovery_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    candidate = tmp_path / "env.settings.yaml"
    monkeypatch.setenv("TESTKIT_SETTINGS_FILE", str(candidate))
    assert resolve_settings_file() == candidate


def test_settings_discovery_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    settings_file = tmp_path / "testkit.settings.yaml"
    settings_file.write_text("paths:\n  root: /tmp/cwd-root\n", encoding="utf-8")
    assert resolve_settings_file() == settings_file


def test_dataset_env_var_auto_derivation() -> None:
    assert dataset_env_var("genetic") == "TESTKIT_DATASETS__GENETIC"
    assert dataset_env_var("bt_phenotype") == "TESTKIT_DATASETS__BT_PHENOTYPE"
    assert dataset_env_var("e2e-genetic") == "TESTKIT_DATASETS__E2E-GENETIC"


def test_nested_environment_variables_populate_pydantic_settings_models(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TESTKIT_EMPIROAR__BIN", "/tmp/empiroar")
    monkeypatch.setenv("TESTKIT_REFERENCE__FORCE_DOWNLOAD", "true")
    reset_settings()

    settings = TestkitSettings()

    assert issubclass(EmpiroarSettings, BaseModel)
    assert issubclass(ReferenceSettings, BaseModel)
    assert settings.empiroar.bin == "/tmp/empiroar"
    assert settings.reference.force_download is True


def test_dataset_env_overrides_are_not_merged_into_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    genetic = tmp_path / "genetic.roar"
    genetic.mkdir()
    monkeypatch.setenv("TESTKIT_DATASETS__GENETIC", str(genetic))
    settings = TestkitSettings()
    assert not hasattr(settings, "datasets")


def test_settings_init_writes_starter_yaml(tmp_path: Path) -> None:
    target = tmp_path / "starter.yaml"
    with pytest.raises(SystemExit) as exc:
        SettingsInitCommand(output=UPath(target)).cli_cmd()
    assert exc.value.code == 0
    assert target.is_file()
    assert "cases:" in target.read_text(encoding="utf-8")
    assert "definitions_module" not in target.read_text(encoding="utf-8")


def test_settings_show_json() -> None:
    with pytest.raises(SystemExit) as exc:
        SettingsShowCommand(emit_json=True).cli_cmd()
    assert exc.value.code == 0


def test_settings_reference_is_generated_from_settings_models() -> None:
    reference = settings_reference()

    assert reference["empiroar.mechanism"] == {
        "description": "Empiroar invocation mechanism.",
        "default": "pyo3",
        "environment_variable": "TESTKIT_EMPIROAR__MECHANISM",
    }
    assert reference["catalog"] == {
        "description": "Optional settings-authored dataset catalog.",
        "default": None,
        "environment_variable": "TESTKIT_CATALOG",
    }
    assert reference["catalog.datasets"]["default"] == []
    assert reference["catalog.datasets"]["environment_variable"] == (
        "TESTKIT_CATALOG__DATASETS"
    )
    assert all(item["description"] for item in reference.values())


def test_settings_reference_reports_schema_defaults_not_derived_values() -> None:
    """Derived path fields document the omittable ``null``, not a derived path.

    ``PathsSettings.derive_child_paths`` fills these in from ``paths.root``, so
    reading defaults off a constructed model would advertise a machine-specific
    absolute path as if an author had to write it.
    """
    reference = settings_reference()

    for argument in (
        "paths.storage_root",
        "paths.history_store_root",
        "paths.reference_cache_dir",
    ):
        assert reference[argument]["default"] is None

    root_default = reference["paths.root"]["default"]
    assert isinstance(root_default, str)
    assert root_default.endswith(".empiroar_testkit")


def test_settings_help_json_output_prints_keyed_reference(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run_cli(["settings", "help", "--json-output"]) == 0

    assert json.loads(capsys.readouterr().out) == settings_reference()


def test_config_subcommand_is_not_available(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run_cli(["config", "help"]) == 2
    assert "invalid choice: 'config'" in capsys.readouterr().err


@pytest.mark.parametrize("settings_flag", ["--settings", "--settings-file"])
def test_global_settings_file_flag_composes_with_settings_subcommand(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    settings_flag: str,
) -> None:
    settings_file = tmp_path / "custom.settings.yaml"
    settings_file.write_text(
        f"paths:\n  root: {tmp_path / 'state'}\n",
        encoding="utf-8",
    )

    assert (
        run_cli([settings_flag, str(settings_file), "settings", "show", "--json"]) == 0
    )

    assert json.loads(capsys.readouterr().out)["paths"]["root"] == str(
        tmp_path / "state"
    )


def test_settings_validate_rejects_missing_explicit_settings_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing = tmp_path / "missing.settings.yaml"

    assert run_cli(["--settings", str(missing), "settings", "validate"]) == 1
    stderr = "".join(capsys.readouterr().err.split())
    expected = "".join(f"settings file not found: {missing}".split())
    assert expected in stderr


def test_settings_help_prints_human_readable_reference(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run_cli(["settings", "help"]) == 0

    output = capsys.readouterr().out
    assert "empiroar.mechanism" in output
    assert "Empiroar invocation mechanism." in output
    assert "pyo3" in output
    assert "TESTKIT_EMPIROAR__MECHANISM" in output


def test_settings_help_prints_human_reference_in_sorted_order(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run_cli(["settings", "help"]) == 0

    output = capsys.readouterr().out
    assert output.index("catalog") < output.index("empiroar.bin")
    assert output.index("empiroar.bin") < output.index("paths.root")


@pytest.mark.parametrize("json_output", [False, True])
def test_settings_help_ignores_invalid_ambient_settings(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    json_output: bool,
) -> None:
    monkeypatch.setenv("TESTKIT_REFERENCE__FORCE_DOWNLOAD", "not-a-bool")
    reset_settings()
    argv = ["settings", "help"]
    if json_output:
        argv.append("--json-output")

    assert run_cli(argv) == 0

    output = capsys.readouterr().out
    if json_output:
        assert json.loads(output) == settings_reference()
    else:
        monkeypatch.delenv("TESTKIT_REFERENCE__FORCE_DOWNLOAD")
        reset_settings()
        assert run_cli(["settings", "help"]) == 0
        assert output == capsys.readouterr().out


def test_settings_show_provenance_json(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    configure_settings(
        settings=TestkitSettings(
            paths=PathsSettings(root=UPath(tmp_path / "testkit-state"))
        )
    )
    with pytest.raises(SystemExit) as exc:
        SettingsShowCommand(provenance=True, emit_json=True).cli_cmd()
    assert exc.value.code == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["paths.root"]["value"] == str(tmp_path / "testkit-state")


def test_settings_validate_fails_missing_cli_bin(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_settings(
        settings=TestkitSettings(empiroar=EmpiroarSettings(mechanism="cli", bin=None))
    )
    with pytest.raises(SystemExit) as exc:
        SettingsValidateCommand().cli_cmd()
    assert exc.value.code == 1
    assert "empiroar.bin is required" in capsys.readouterr().err


def test_settings_validate_skips_writability_probe_for_remote_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Remote roots must not be probed for writability.

    ``UPath.mkdir(parents=True)`` on an ``s3://`` path walks the parents,
    including the bucket itself. When the role can list the bucket, s3fs
    skips creation; when it cannot (like the CI role), s3fs concludes the
    bucket is absent and attempts ``s3:CreateBucket``, failing validation
    for roots the role can otherwise write to. Remote roots are therefore
    only validated for being set, never touched.
    """
    s3_path_type = type(UPath("s3://anything/key"))

    def _remote_touched(*args: object, **kwargs: object) -> None:
        raise AssertionError("remote root filesystem accessed during validate")

    for op in ("mkdir", "write_text", "unlink"):
        monkeypatch.setattr(s3_path_type, op, _remote_touched)

    configure_settings(
        settings=TestkitSettings(
            paths=PathsSettings(
                root=UPath(tmp_path / "testkit-state"),
                storage_root=UPath("s3://example-bucket/empiroar/testkit/storage"),
                history_store_root=UPath(
                    "s3://example-bucket/empiroar/testkit/history_store"
                ),
            )
        )
    )
    with pytest.raises(SystemExit) as exc:
        SettingsValidateCommand().cli_cmd()
    assert exc.value.code == 0
    assert (tmp_path / "testkit-state").is_dir()


def test_settings_validate_rejects_unknown_check_in_provider_case_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A misspelled check in a provider case file must fail validation.

    Build-time check-name validation replaced the parse-time pydantic
    validator, so ``testkit settings validate`` has to exercise it. It only ever
    validated the removed ``cases.yaml_files`` collection, which meant a
    provider case file naming a nonexistent check validated clean and failed
    later during materialization.
    """
    case_file = tmp_path / "cases" / "case.yaml"
    case_file.parent.mkdir(parents=True)
    case_file.write_text(
        """
type: empiroar.testkit.dagster.TestkitComponent
attributes:
  cases:
    - name: misspelled_check_case
      datasets: {}
      tool_executions:
        - tool: wgr
          inputs: {}
          emits: [loco_offsets]
      checks:
        - name: rows_present
          primary_output: loco_offsets
          check: MisspelledCheck
""".strip(),
        encoding="utf-8",
    )
    settings_file = tmp_path / "testkit.settings.yaml"
    settings_file.write_text(
        f"paths:\n  root: {tmp_path / 'state'}\nproviders:\n"
        "  case_files:\n    - cases/case.yaml\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    configure_settings(settings_file=settings_file)

    with pytest.raises(SystemExit) as exc:
        SettingsValidateCommand().cli_cmd()

    assert exc.value.code == 1
    stderr = " ".join(capsys.readouterr().err.split())
    assert "misspelled_check_case" in stderr
    assert "unknown check type 'MisspelledCheck'" in stderr
    assert "known:" in stderr


def _clear_testkit_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drop ambient ``TESTKIT_*`` overrides so the environment layer is empty.

    ``settings_with_provenance`` builds a real environment layer, so any
    ``TESTKIT_*`` variable exported by the surrounding shell or CI job would
    otherwise reassign a source label out from under these assertions.
    ``TESTKIT_SETTINGS_FILE`` is discovery, not a settings value, and is left
    alone so ``no_ambient_settings_file`` style isolation keeps working.
    """
    for name in list(os.environ):
        if name.startswith("TESTKIT_") and name != SETTINGS_FILE_ENV:
            monkeypatch.delenv(name, raising=False)


def test_settings_with_provenance_marks_derived_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_testkit_env(monkeypatch)
    settings_file = tmp_path / "testkit.settings.yaml"
    settings_file.write_text("paths:\n  root: /tmp/testkit-root\n", encoding="utf-8")
    configure_settings(settings_file=settings_file)
    provenance = settings_with_provenance()
    assert provenance["paths.storage_root"].source == "derived"


def test_settings_with_provenance_prefers_a_supplied_child_path_over_derived(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A child path the file supplies is credited to the file, not ``derived``."""
    _clear_testkit_env(monkeypatch)
    settings_file = tmp_path / "testkit.settings.yaml"
    settings_file.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "root": str(tmp_path / "root"),
                    "storage_root": "s3://bucket/storage",
                }
            }
        ),
        encoding="utf-8",
    )
    configure_settings(settings_file=settings_file)

    provenance = settings_with_provenance()

    assert provenance["paths.storage_root"].source == "yaml"
    assert provenance["paths.storage_root"].value == "s3://bucket/storage"
    # The children the file omits are still derived from `paths.root`.
    assert provenance["paths.history_store_root"].source == "derived"
    assert provenance["paths.reference_cache_dir"].source == "derived"


def test_settings_with_provenance_credits_the_settings_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A key the settings file supplies reports ``yaml``, not ``default``.

    Regression: every comparison layer was built with a bare
    ``TestkitSettings()``, which re-runs the whole pipeline in
    ``settings_customise_sources`` and merges the discovered file and the
    environment underneath. The "defaults" baseline therefore equalled the
    fully resolved config, the first branch of the cascade matched every field,
    and ``settings show --provenance`` reported ``default`` for every setting
    while in fact serving values read from the file -- indistinguishable, to a
    reader, from the file never being found at all.
    """
    _clear_testkit_env(monkeypatch)
    settings_file = tmp_path / "testkit.settings.yaml"
    settings_file.write_text(
        yaml.safe_dump(
            {
                "paths": {"root": str(tmp_path / "from-yaml")},
                "empiroar": {"mechanism": "cli", "bin": "/opt/empiroar/bin/empiroar"},
                "reference": {"force_download": False},
            }
        ),
        encoding="utf-8",
    )
    configure_settings(settings_file=settings_file)

    provenance = settings_with_provenance()

    assert provenance["paths.root"].source == "yaml"
    assert provenance["paths.root"].value == str(tmp_path / "from-yaml")
    assert provenance["empiroar.mechanism"].source == "yaml"
    assert provenance["empiroar.bin"].source == "yaml"
    # The file restates the field default for this one. The file still gets the
    # credit: `default` is checked last precisely so that an author asking
    # "is my file being read?" is not told "no" by a redundant key.
    assert provenance["reference.force_download"].source == "yaml"


def test_settings_with_provenance_credits_the_environment_over_the_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``TESTKIT_*`` outranks the same key in the file, and provenance says so.

    This is the pairing that matters operationally: CI reads the committed
    ``testkit.settings.yaml`` and overrides the build profile, mechanism, and
    binary per job through ``TESTKIT_EMPIROAR__*``. Provenance is the only
    readout that distinguishes "the job's override took" from "the file won".
    """
    _clear_testkit_env(monkeypatch)
    settings_file = tmp_path / "testkit.settings.yaml"
    settings_file.write_text(
        yaml.safe_dump(
            {
                "paths": {"root": str(tmp_path / "from-yaml")},
                "empiroar": {"mechanism": "pyo3", "build_profile": "dev"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("TESTKIT_EMPIROAR__BUILD_PROFILE", "release")
    configure_settings(settings_file=settings_file)

    provenance = settings_with_provenance()

    assert provenance["empiroar.build_profile"].source == "env"
    assert provenance["empiroar.build_profile"].value == "release"
    # Keys the environment leaves alone stay with the file.
    assert provenance["empiroar.mechanism"].source == "yaml"
    assert provenance["paths.root"].source == "yaml"


def test_settings_with_provenance_reports_default_for_unsupplied_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A key no layer supplies is ``default``, even though every layer agrees.

    The cascade tests the environment first, since it outranks the file, so
    credit has to be gated on a layer actually supplying the key. Value
    equality alone would label every default-valued field ``env``, because an
    empty environment layer resolves to exactly the field defaults.
    """
    _clear_testkit_env(monkeypatch)
    settings_file = tmp_path / "testkit.settings.yaml"
    settings_file.write_text(
        yaml.safe_dump({"paths": {"root": str(tmp_path / "from-yaml")}}),
        encoding="utf-8",
    )
    configure_settings(settings_file=settings_file)

    provenance = settings_with_provenance()

    assert provenance["empiroar.mechanism"].source == "default"
    assert provenance["empiroar.mechanism"].value == "pyo3"
    assert provenance["providers.strategies"].source == "default"
    assert provenance["reference.gcs_bearer_token"].source == "default"


def test_settings_with_provenance_credits_cli_over_file_and_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An explicit override outranks both ambient layers that also set the key."""
    _clear_testkit_env(monkeypatch)
    settings_file = tmp_path / "testkit.settings.yaml"
    settings_file.write_text(
        yaml.safe_dump({"paths": {"root": str(tmp_path / "from-yaml")}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("TESTKIT_PATHS__ROOT", str(tmp_path / "from-env"))
    configure_settings(settings_file=settings_file)
    configure_settings(
        settings=TestkitSettings(paths=PathsSettings(root=UPath(tmp_path / "from-cli")))
    )

    provenance = settings_with_provenance()

    assert provenance["paths.root"].source == "cli"
    assert provenance["paths.root"].value == str(tmp_path / "from-cli")


def test_settings_with_provenance_credits_a_file_authored_catalog(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The reported symptom: a file-authored catalog labelled ``default``.

    ``catalog`` defaults to ``None``, so populated ``catalog.datasets`` can only
    have come from a settings file or the environment. Reporting it as a field
    default was the plainest evidence the baseline layer was contaminated.
    """
    _clear_testkit_env(monkeypatch)
    settings_file = tmp_path / "testkit.settings.yaml"
    settings_file.write_text(
        yaml.safe_dump(
            {
                "paths": {"root": str(tmp_path / "state")},
                "catalog": {
                    "datasets": [
                        {
                            "alias": "sample",
                            "version": "v1",
                            "kind": "file",
                            "source": "s3://bucket/sample.parquet",
                        }
                    ],
                    "default_input_mapping": {"source": "sample@v1"},
                },
            }
        ),
        encoding="utf-8",
    )
    configure_settings(settings_file=settings_file)

    provenance = settings_with_provenance()

    assert provenance["catalog.datasets"].source == "yaml"
    assert provenance["catalog.default_input_mapping"].source == "yaml"
    # A key omitted inside a section the file does supply is still a default.
    assert provenance["catalog.storage_prefix"].source == "default"


def test_settings_as_env_exports_active_settings_file(tmp_path: Path) -> None:
    settings_file = tmp_path / "testkit.settings.yaml"
    settings_file.write_text("paths:\n  root: /tmp/testkit-root\n", encoding="utf-8")
    configure_settings(settings_file=settings_file)
    assert settings_as_env() == {SETTINGS_FILE_ENV: str(settings_file)}


def test_dagster_select_from_cases_joins_asset_keys() -> None:
    cases = [
        CatalogCase(
            asset_key="fixture_gwas_smoke/gwas",
            group=None,
            labels={},
            case_id=None,
        ),
        CatalogCase(
            asset_key="other_case/wgr",
            group=None,
            labels={},
            case_id=None,
        ),
    ]
    assert dagster_select_from_cases(cases) == "fixture_gwas_smoke/gwas,other_case/wgr"


def test_starter_settings_yaml_is_valid_yaml() -> None:
    parsed = yaml.safe_load(starter_settings_yaml())
    assert parsed["providers"] == {}
    assert parsed["paths"]["root"] == "~/.empiroar_testkit"


def test_cases_settings_block_is_gone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``cases.yaml_files`` must not be validated and then silently dropped.

    A settings file that declared it would pass ``testkit settings validate`` and
    then silently produce no cases; cases are declared through
    ``providers.case_files``. Settings use ``extra="ignore"``, so a stale
    ``cases:`` block must not raise -- it must simply not be a settings field,
    which is what keeps the silent no-op from coming back.
    """
    monkeypatch.chdir(tmp_path)
    settings_file = tmp_path / "testkit.settings.yaml"
    settings_file.write_text(
        "cases:\n  yaml_files:\n    - cases/legacy.yaml\n", encoding="utf-8"
    )
    reset_settings()

    settings = TestkitSettings()

    assert not hasattr(settings, "cases")
    assert "cases" not in settings.model_dump()


@pytest.mark.usefixtures("no_ambient_settings_file")
def test_catalog_is_optional() -> None:
    """No catalog block anywhere means no catalog.

    Uses the discovery-neutralizing fixture rather than ``chdir``: escaping the
    repository root only defeats the *cwd* candidate in
    ``resolve_settings_file``, leaving the ``~/.empiroar_testkit`` candidate to
    fail this on any machine where a developer has written one.
    """
    assert TestkitSettings().catalog is None


def test_catalog_rejects_duplicate_alias_version() -> None:
    with pytest.raises(ValidationError, match="duplicate catalog dataset.*genetic.*v1"):
        CatalogSettings(
            datasets=[
                CatalogDatasetEntrySettings(alias="genetic"),
                CatalogDatasetEntrySettings(alias="genetic", version="v1"),
            ]
        )


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"alias": " "}, "alias"),
        ({"alias": "genetic", "version": " "}, "version"),
        ({"alias": "genetic", "source": " "}, "source"),
    ],
)
def test_catalog_dataset_rejects_blank_fields(
    payload: dict[str, str], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        CatalogDatasetEntrySettings.model_validate(payload)


@pytest.mark.parametrize(
    "segment",
    [".", "..", "nested/path", r"nested\path", "/absolute"],
)
def test_catalog_dataset_rejects_unsafe_identity_segments(segment: str) -> None:
    with pytest.raises(ValidationError, match="safe non-empty path segment"):
        CatalogDatasetEntrySettings(alias=segment)
    with pytest.raises(ValidationError, match="safe non-empty path segment"):
        CatalogDatasetEntrySettings(alias="fixture", version=segment)


def test_catalog_rejects_blank_slots_and_malformed_default_refs() -> None:
    with pytest.raises(ValidationError, match="slot"):
        CatalogSettings(default_input_mapping={" ": "genetic@v1"})
    with pytest.raises(ValidationError, match="dataset ref"):
        CatalogSettings(default_input_mapping={"genetic": "genetic@"})
    with pytest.raises(ValidationError, match="safe non-empty path segment"):
        CatalogSettings(default_input_mapping={"genetic": "genetic@.."})


def test_catalog_source_only_rows_do_not_require_storage_prefix(tmp_path: Path) -> None:
    from empiroar.testkit.adapters.catalog import catalog_entries_from_settings

    entries = catalog_entries_from_settings(
        CatalogSettings(
            datasets=[
                CatalogDatasetEntrySettings(
                    alias="genetic", source="fixtures/genetic.roar", kind="directory"
                )
            ]
        ),
        settings_dir=tmp_path,
    )
    assert entries == (
        DatasetCatalogEntry(
            alias="genetic",
            version="v1",
            source=str(tmp_path / "fixtures/genetic.roar"),
            kind="directory",
            source_mode="explicit",
        ),
    )


def test_catalog_convention_rows_compose_relative_storage_prefix(
    tmp_path: Path,
) -> None:
    from empiroar.testkit.adapters.catalog import catalog_entries_from_settings
    from empiroar.testkit.core.datasets import DatasetCatalogEntry

    entries = catalog_entries_from_settings(
        CatalogSettings(
            storage_prefix="catalog-root/",
            datasets=[CatalogDatasetEntrySettings(alias="genetic", version="v3")],
        ),
        settings_dir=tmp_path,
    )
    assert entries == (
        DatasetCatalogEntry(
            alias="genetic",
            version="v3",
            source=str(tmp_path / "catalog-root/datasets/genetic/v3") + "/",
            kind="file",
            source_mode="convention",
        ),
    )


def test_catalog_convention_rows_require_storage_prefix(tmp_path: Path) -> None:
    from empiroar.testkit.adapters.catalog import catalog_entries_from_settings

    with pytest.raises(ValueError, match="storage_prefix.*genetic.*v1"):
        catalog_entries_from_settings(
            CatalogSettings(datasets=[CatalogDatasetEntrySettings(alias="genetic")]),
            settings_dir=tmp_path,
        )


def test_catalog_remote_sources_and_prefixes_are_preserved() -> None:
    from empiroar.testkit.adapters.catalog import catalog_entries_from_settings

    explicit, convention = catalog_entries_from_settings(
        CatalogSettings(
            storage_prefix="s3://bucket/catalog/",
            datasets=[
                CatalogDatasetEntrySettings(
                    alias="explicit", source="gs://bucket/path/data.parquet"
                ),
                CatalogDatasetEntrySettings(alias="convention", version="v2"),
            ],
        ),
        settings_dir=Path("/unused"),
    )
    assert explicit.source == "gs://bucket/path/data.parquet"
    assert explicit.source_mode == "explicit"
    assert convention.source == "s3://bucket/catalog/datasets/convention/v2/"
    assert convention.source_mode == "convention"


def _discoverable_settings_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str
) -> Path:
    settings_file = tmp_path / "testkit.settings.yaml"
    settings_file.write_text(body, encoding="utf-8")
    monkeypatch.setenv(SETTINGS_FILE_ENV, str(settings_file))
    reset_settings()
    return settings_file


def test_ambient_construction_layers_the_discovered_file_under_supplied_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hazard `isolated` exists to remove, pinned so it cannot be mistaken.

    ``BaseSettings`` merges sources per *nested key*, not per top-level block, so
    a caller supplying one ``providers`` key silently inherits every key it did
    not supply. Framework tests naming two strategy refs inherited a whole
    provider bundle this way and collided with it.
    """
    _discoverable_settings_file(
        tmp_path,
        monkeypatch,
        "providers:\n  checks:\n    - ambient:Check\n  strategies:\n    - ambient\n",
    )

    layered = TestkitSettings.model_validate(
        {"providers": {"strategies": ["supplied"]}}
    )

    assert layered.providers.strategies == ["supplied"]
    assert layered.providers.checks == ["ambient:Check"]


def test_isolated_ignores_the_discovered_settings_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _discoverable_settings_file(
        tmp_path,
        monkeypatch,
        "providers:\n  checks:\n    - ambient:Check\n",
    )

    isolated = TestkitSettings.isolated(providers={"strategies": ["supplied"]})

    assert isolated.providers.strategies == ["supplied"]
    assert isolated.providers.checks == []


def test_isolated_ignores_environment_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TESTKIT_EMPIROAR__BUILD_PROFILE", "from-env")

    assert TestkitSettings().empiroar.build_profile == "from-env"
    assert TestkitSettings.isolated().empiroar.build_profile == "dev"


def test_isolated_still_applies_defaults_and_derived_paths() -> None:
    isolated = TestkitSettings.isolated(paths={"root": "/tmp/isolated-root"})

    assert isolated.paths.storage_root == UPath("/tmp/isolated-root/storage")
    assert isolated.paths.history_store_root == UPath(
        "/tmp/isolated-root/history_store"
    )
    assert isolated.empiroar.mechanism == "pyo3"


def test_isolated_validates_its_input(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        TestkitSettings.isolated(empiroar={"mechanism": "not-a-mechanism"})


def test_isolation_unwinds_when_validation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed ``isolated`` call must not leave later construction isolated.

    The flag is scoped to the call; restoring it in a ``finally`` is what keeps a
    ``ValidationError`` from silently disabling settings discovery for the rest of
    the process.
    """
    _discoverable_settings_file(
        tmp_path,
        monkeypatch,
        "providers:\n  checks:\n    - ambient:Check\n",
    )

    with pytest.raises(ValidationError):
        TestkitSettings.isolated(empiroar={"mechanism": "not-a-mechanism"})

    assert TestkitSettings().providers.checks == ["ambient:Check"]

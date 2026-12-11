"""Pydantic-settings CLI models for the testkit command-line interface."""

from __future__ import annotations

import json
import os
import sys

import yaml
from upath import UPath
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    CliApp,
    CliSubCommand,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from empiroar.testkit.cli import present
from empiroar.testkit.cli.commands import (
    cmd_list,
    cmd_run,
    cmd_history,
    cmd_sync,
    cmd_backfill,
    cmd_cache_warm,
    cmd_cohort_plot,
    cmd_dev,
    cmd_promote,
    cmd_promote_run,
)
from empiroar.testkit.core.interfaces import BaselineKind
from empiroar.testkit.core.paths import TestkitPath, is_remote, local_path
from empiroar.testkit.settings import (
    DEFAULT_DEFINITIONS_MODULE,
    WORKSPACE_CONTENT,
    WORKSPACE_FILENAME,
    configure_settings,
    get_settings,
    resolve_settings_file,
    settings_with_provenance,
    settings_reference,
    starter_settings_yaml,
)


class PathRootsMixin(BaseModel):
    storage_root: TestkitPath | None = Field(
        default=None,
        description="Override the output blob storage root for this command.",
    )
    history_store_root: TestkitPath | None = Field(
        default=None,
        description="Override the Delta history store root for this command.",
    )


class ListCommand(BaseModel):
    """List configured case asset keys and metadata."""

    module: str = Field(
        default=DEFAULT_DEFINITIONS_MODULE,
        description=(
            "Python module exporting Dagster definitions. Must expose a `defs` object."
        ),
    )
    emit_json: bool = Field(
        default=False,
        validation_alias=AliasChoices("json"),
        description='Print {"cases": [...]} as JSON instead of a human-readable table.',
    )

    def cli_cmd(self) -> None:
        raise SystemExit(cmd_list(self))


class RunCommand(PathRootsMixin):
    """Run configured testkit cases and emit a run report."""

    module: str = Field(
        default=DEFAULT_DEFINITIONS_MODULE,
        description=(
            "Python module exporting Dagster definitions. Must expose a `defs` object."
        ),
    )
    select: str | None = Field(
        default=None,
        description=(
            "Select assets to run. Tag tokens (case:value), prefix wildcards (*), "
            "and exact asset keys are supported. Subprocess mode resolves testkit "
            "selection to Dagster asset keys automatically."
        ),
    )
    emit_json: bool = Field(
        default=False,
        validation_alias=AliasChoices("json"),
        description="Print the run report as JSON to stdout.",
    )
    json_output: str | None = Field(
        default=None,
        description=(
            "Write the run report JSON to this file. When --json is not set, the file "
            "is written without printing JSON to stdout."
        ),
    )
    in_process: bool = Field(
        default=False,
        description=(
            "Run Dagster in the current Python process instead of a subprocess. "
            "Useful for debugging; subprocess mode is the default."
        ),
    )
    instance: bool = Field(
        default=False,
        description=(
            "Use the persisted Dagster instance from DAGSTER_HOME instead of a "
            "temporary instance."
        ),
    )
    dagster_success_only: bool = Field(
        default=False,
        description=(
            "Return exit code 0 when Dagster succeeds, even if recorded checks fail."
        ),
    )
    since: str | None = Field(
        default=None,
        description=(
            "ISO-8601 datetime limiting run-status reconciliation to newer Dagster runs."
        ),
    )
    promote: bool = Field(
        default=False,
        description=(
            "After a successful run, promote every recorded tool execution output to "
            "the default correctness and performance baselines for its output type."
        ),
    )
    traceback: bool = Field(
        default=False,
        description=(
            "Print full tracebacks for run failures instead of the condensed error "
            "message: Dagster step errors keep their stack and cause chain, and the "
            "captured Dagster subprocess output is reported verbatim."
        ),
    )

    def cli_cmd(self) -> None:
        raise SystemExit(cmd_run(self))


class HistoryCommand(BaseModel):
    """Query recorded run history from the Delta history store."""

    case: str | None = Field(
        default=None,
        description="Filter to runs for a case id.",
    )
    asset: str | None = Field(
        default=None,
        description="Filter to runs that recorded a tool execution for an asset key.",
    )
    latest: bool = Field(
        default=False,
        description="Return only the newest matching run.",
    )
    limit: int = Field(
        default=10,
        description="Maximum number of run rows to return before --latest is applied.",
    )
    emit_json: bool = Field(
        default=False,
        validation_alias=AliasChoices("json"),
        description='Print {"history": [...]} as JSON instead of a human-readable table.',
    )
    history_store_root: TestkitPath | None = Field(
        default=None,
        description="Read history from a non-default Delta history store root.",
    )

    def cli_cmd(self) -> None:
        raise SystemExit(cmd_history(self))


class SyncCommand(BaseModel):
    """Destructively copy Delta history tables between filesystem roots."""

    source: TestkitPath = Field(
        validation_alias=AliasChoices("source", "from"),
        description="Source history store root to copy from.",
    )
    destination: TestkitPath = Field(
        validation_alias=AliasChoices("destination", "to"),
        description=(
            "Destination history store root. Existing destination table directories "
            "that are copied are replaced."
        ),
    )
    force: bool = Field(
        description=(
            "Confirm replacement of every destination table directory present in "
            "the source. Required because sync is not a row-level merge."
        ),
    )
    emit_json: bool = Field(
        default=False,
        validation_alias=AliasChoices("json"),
        description="Print a JSON summary of copied tables instead of human-readable output.",
    )

    def cli_cmd(self) -> None:
        raise SystemExit(cmd_sync(self))


class BackfillCommand(PathRootsMixin):
    """Backfill run status into the history store from a Dagster instance."""

    since: str | None = Field(
        default=None,
        description=(
            "ISO-8601 datetime limiting backfill to Dagster runs newer than this "
            "timestamp."
        ),
    )
    instance: bool = Field(
        default=False,
        description=(
            "Read runs from the persisted Dagster instance selected by DAGSTER_HOME."
        ),
    )
    emit_json: bool = Field(
        default=False,
        validation_alias=AliasChoices("json"),
        description="Print a JSON summary of the backfill instead of human-readable output.",
    )

    def cli_cmd(self) -> None:
        raise SystemExit(cmd_backfill(self))


class CohortPlotCommand(BaseModel):
    """Plot a history metric trend as an SVG from recorded run metrics."""

    metric: str = Field(
        description="History metric name to plot (for example, duration_seconds).",
    )
    output: TestkitPath = Field(
        description="SVG output path. Parent directories are created if needed.",
    )
    case_id: list[str] | None = Field(
        default=None,
        description="Filter to one or more case ids.",
    )
    env_class: list[str] | None = Field(
        default=None,
        description="Filter to one or more environment classes.",
    )
    build_profile: list[str] | None = Field(
        default=None,
        description="Filter to one or more build profiles.",
    )
    history_store_root: TestkitPath | None = Field(
        default=None,
        description="Read history from a non-default Delta history store root.",
    )
    emit_json: bool = Field(
        default=False,
        validation_alias=AliasChoices("json"),
        description=(
            "Print JSON with metric name, number of points, and output path instead "
            "of human-readable output."
        ),
    )

    def cli_cmd(self) -> None:
        raise SystemExit(cmd_cohort_plot(self))


class DevCommand(BaseModel):
    """Launch the Dagster UI for configured testkit cases."""

    workspace: TestkitPath | None = Field(
        default=None,
        description=(
            "Explicit Dagster workspace.yaml path. Defaults to the framework-owned "
            "cached workspace."
        ),
    )
    host: str | None = Field(
        default=None,
        description="Host passed to `dagster dev`.",
    )
    port: int | None = Field(
        default=None,
        description="Port passed to `dagster dev`.",
    )
    dagster_home: str | None = Field(
        default=None,
        description="Persisted Dagster home directory for the UI process.",
    )
    ephemeral: bool = Field(
        default=False,
        description=(
            "Use a temporary Dagster home under the configured Dagster root instead "
            "of a persisted instance."
        ),
    )

    def cli_cmd(self) -> None:
        raise SystemExit(cmd_dev(self))


class PromoteCommand(PathRootsMixin):
    """Promote a run output to a correctness or performance baseline."""

    asset: str = Field(
        description="Asset key to bless. Copy from `testkit list --json` or a run report.",
    )
    kind: BaselineKind = Field(
        description="Baseline kind to write: correctness or performance.",
    )
    run: str = Field(
        description="Run id whose output should become the baseline.",
    )
    output_type: str = Field(
        default="gwas_results",
        description="Reader type for the promoted output.",
    )
    build_profile: str | None = Field(
        default=None,
        description="Override the build profile recorded on the baseline.",
    )
    env_class: str | None = Field(
        default=None,
        description=(
            "Override the environment class recorded on the baseline. When omitted, "
            "testkit derives it from output metadata when possible."
        ),
    )
    commit: str | None = Field(
        default=None,
        description="Override the git commit recorded on the baseline.",
    )
    invocation_mechanism: str | None = Field(
        default=None,
        description=(
            "Override the invocation mechanism recorded on the baseline (pyo3 or cli)."
        ),
    )
    emit_json: bool = Field(
        default=False,
        validation_alias=AliasChoices("json"),
        description="Print the promoted baseline record as JSON.",
    )

    def cli_cmd(self) -> None:
        raise SystemExit(cmd_promote(self))


class PromoteRunCommand(PathRootsMixin):
    """Promote every recorded tool execution from a run."""

    run: str = Field(
        description="Run id whose recorded tool executions should become baselines.",
    )
    module: str = Field(
        default=DEFAULT_DEFINITIONS_MODULE,
        description=(
            "Python module exporting Dagster definitions used to resolve output types."
        ),
    )
    emit_json: bool = Field(
        default=False,
        validation_alias=AliasChoices("json"),
        description="Print a JSON summary of all promoted baselines.",
    )

    def cli_cmd(self) -> None:
        raise SystemExit(cmd_promote_run(self))


class SettingsShowCommand(BaseModel):
    """Show resolved testkit settings."""

    model_config = ConfigDict(populate_by_name=True)

    provenance: bool = Field(
        default=False,
        description="Include the source of each setting value (cli, yaml, env, default).",
    )
    emit_json: bool = Field(
        default=False,
        validation_alias=AliasChoices("json"),
        description="Print settings as JSON instead of YAML.",
    )

    def cli_cmd(self) -> None:
        settings = get_settings()
        if self.emit_json:
            if self.provenance:
                payload = {
                    field: {"value": item.value, "source": item.source}
                    for field, item in settings_with_provenance().items()
                }
            else:
                payload = settings.model_dump(mode="json")
            print(json.dumps(payload, sort_keys=True, indent=2))
            raise SystemExit(0)

        if self.provenance:
            provenance = {
                field: {"value": item.value, "source": item.source}
                for field, item in settings_with_provenance().items()
            }
            present.show_settings(
                provenance=provenance,
                as_yaml=False,
            )
            raise SystemExit(0)

        yaml_text = yaml.safe_dump(
            settings.model_dump(mode="json"),
            sort_keys=False,
        ).rstrip()
        present.show_settings(
            provenance=None,
            as_yaml=True,
            yaml_text=yaml_text,
        )
        raise SystemExit(0)


class SettingsHelpCommand(BaseModel):
    """Print a reference for testkit settings-file options."""

    json_output: bool = Field(
        default=False,
        description="Print the settings reference as JSON keyed by argument name.",
    )

    def cli_cmd(self) -> None:
        reference = settings_reference()
        if self.json_output:
            print(json.dumps(reference, sort_keys=True, indent=2))
        else:
            present.show_settings_reference(reference)
        raise SystemExit(0)


class SettingsValidateCommand(BaseModel):
    """Validate resolved settings, paths, imports, and case YAML files."""

    def cli_cmd(self) -> None:
        errors: list[str] = []
        settings_file = resolve_settings_file()
        if settings_file is not None and not settings_file.is_file():
            present.show_validation_result(
                errors=[f"settings file not found: {settings_file}"]
            )
            raise SystemExit(1)

        try:
            settings = get_settings()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"settings parse failed: {exc}")
            present.show_validation_result(errors=errors)
            raise SystemExit(1) from exc

        for label, path in (
            ("paths.root", settings.paths.root),
            ("paths.storage_root", settings.paths.storage_root),
            ("paths.history_store_root", settings.paths.history_store_root),
            ("paths.reference_cache_dir", settings.paths.reference_cache_dir),
        ):
            if path is None:
                errors.append(f"{label} is not set")
                continue
            if is_remote(path):
                continue
            try:
                path.mkdir(parents=True, exist_ok=True)
                probe = path / ".testkit_write_probe"
                probe.write_text("ok", encoding="utf-8")
                probe.unlink()
            except OSError as exc:
                errors.append(f"{label} is not writable: {path} ({exc})")

        if settings.empiroar.mechanism == "cli":
            bin_path = settings.empiroar.bin
            if not bin_path:
                errors.append("empiroar.bin is required when empiroar.mechanism=cli")
            else:
                try:
                    path = local_path(bin_path, purpose="empiroar.bin")
                except ValueError as exc:
                    errors.append(str(exc))
                else:
                    if not path.is_file():
                        errors.append(f"empiroar.bin does not exist: {bin_path}")
                    elif not os.access(path, os.X_OK):
                        errors.append(f"empiroar.bin is not executable: {bin_path}")

        from empiroar.testkit.plugins import resolve_plugins

        # resolve_plugins performs the same provider resolution and case-config
        # check validation the definitions build performs, so `settings validate`
        # reports what a build would reject without duplicating the rules here.
        try:
            resolve_plugins(settings)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"providers failed to resolve: {exc}")

        if errors:
            present.show_validation_result(errors=errors)
            raise SystemExit(1)
        present.show_validation_result(errors=[])
        raise SystemExit(0)


class SettingsInitCommand(BaseModel):
    """Write a starter testkit.settings.yaml file."""

    output: TestkitPath | None = Field(
        default=None,
        description=(
            "Destination path for the starter settings file. Defaults to "
            "./testkit.settings.yaml in the current directory."
        ),
    )
    with_workspace: bool = Field(
        default=False,
        description=(
            "Also write a local workspace.yaml for users who call `dagster dev` "
            "directly. Not required for `testkit dev`."
        ),
    )

    def cli_cmd(self) -> None:
        target = self.output or UPath.cwd() / "testkit.settings.yaml"
        if target.exists():
            present.print_error(f"refusing to overwrite existing file: {target}")
            raise SystemExit(1)
        target.write_text(starter_settings_yaml(), encoding="utf-8")
        present.print_success(f"wrote starter settings to {target}")
        if self.with_workspace:
            workspace_target = UPath.cwd() / WORKSPACE_FILENAME
            if workspace_target.exists():
                present.print_error(
                    f"refusing to overwrite existing file: {workspace_target}"
                )
                raise SystemExit(1)
            workspace_target.write_text(WORKSPACE_CONTENT, encoding="utf-8")
            present.print_success(f"wrote workspace to {workspace_target}")
        raise SystemExit(0)


class SettingsCommand(BaseModel):
    """Inspect, validate, or initialize testkit settings."""

    show: CliSubCommand[SettingsShowCommand] = Field(
        description="Show resolved testkit settings.",
    )
    help: CliSubCommand[SettingsHelpCommand] = Field(
        description="Print a reference for settings-file options.",
    )
    validate_: CliSubCommand[SettingsValidateCommand] = Field(
        validation_alias=AliasChoices("validate"),
        description="Validate resolved settings, paths, imports, and case YAML files.",
    )
    init: CliSubCommand[SettingsInitCommand] = Field(
        description="Write a starter testkit.settings.yaml file.",
    )

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


class CacheWarmCommand(BaseModel):
    """Materialize selected catalog datasets into the local reference cache."""

    module: str = Field(
        default=DEFAULT_DEFINITIONS_MODULE,
        description="Python module exporting Dagster definitions for case selection.",
    )
    select: str | None = Field(
        default=None,
        description="Select case assets using the same tokens as testkit run.",
    )
    all: bool = Field(
        default=False,
        description="Warm datasets for all configured cases (also the default).",
    )
    json_output: str | None = Field(
        default=None,
        description="Write the JSON cache-warm records to this file.",
    )

    @model_validator(mode="after")
    def _validate_selection(self) -> CacheWarmCommand:
        if self.all and self.select is not None:
            raise ValueError("--all and --select cannot be used together")
        return self

    def cli_cmd(self) -> None:
        raise SystemExit(cmd_cache_warm(self))


class CacheCommand(BaseModel):
    """Manage the local reference dataset cache."""

    warm: CliSubCommand[CacheWarmCommand] = Field(
        description="Materialize catalog datasets needed by selected cases.",
    )

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


class TestkitCli(BaseSettings):
    model_config = SettingsConfigDict(
        nested_model_default_partial_update=True,
        case_sensitive=True,
        cli_hide_none_type=True,
        cli_avoid_json=True,
        cli_enforce_required=True,
        cli_implicit_flags=True,
        cli_kebab_case=True,
        cli_shortcuts={"settings-file": "settings"},
    )

    settings_file: TestkitPath | None = Field(
        default=None,
        description=(
            "Path to testkit.settings.yaml. When omitted, settings resolve through "
            "the normal discovery path."
        ),
    )
    list: CliSubCommand[ListCommand] = Field(
        description="List configured case asset keys and metadata.",
    )
    run: CliSubCommand[RunCommand] = Field(
        description="Run configured testkit cases and emit a run report.",
    )
    history: CliSubCommand[HistoryCommand] = Field(
        description="Query recorded run history from the Delta history store.",
    )
    sync: CliSubCommand[SyncCommand] = Field(
        description="Destructively copy Delta history tables between filesystem roots.",
    )
    backfill: CliSubCommand[BackfillCommand] = Field(
        description="Backfill run status into the history store from a Dagster instance.",
    )
    cohort_plot: CliSubCommand[CohortPlotCommand] = Field(
        description="Plot a history metric trend as an SVG from recorded run metrics.",
    )
    dev: CliSubCommand[DevCommand] = Field(
        description="Launch the Dagster UI for configured testkit cases.",
    )
    promote: CliSubCommand[PromoteCommand] = Field(
        description="Promote a run output to a correctness or performance baseline.",
    )
    promote_run: CliSubCommand[PromoteRunCommand] = Field(
        description="Promote every recorded tool execution from a run.",
    )
    cache: CliSubCommand[CacheCommand] = Field(
        description="Manage the local reference dataset cache.",
    )
    settings: CliSubCommand[SettingsCommand] = Field(
        description="Inspect, validate, or initialize testkit settings.",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings,)

    def cli_cmd(self) -> None:
        if self.settings is None or self.settings.help is None:
            configure_settings(settings_file=self.settings_file)
        CliApp.run_subcommand(self)


def run_cli(argv: list[str] | None = None) -> int:
    try:
        CliApp.run(TestkitCli, cli_args=argv, cli_exit_on_error=True)
    except ValidationError as exc:
        print(exc, file=sys.stderr)
        return 2
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        print(code, file=sys.stderr)
        return 1
    return 0

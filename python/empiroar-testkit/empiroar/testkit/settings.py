"""Centralized testkit settings (CLI, YAML, env, .env)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal, Self, get_args

from upath import UPath

from pydantic import (
    BaseModel,
    Field,
    TypeAdapter,
    field_validator,
    model_validator,
)
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    EnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from empiroar.testkit.core.dataset_identity import (
    validate_dataset_identity_segment,
)
from empiroar.testkit.core.paths import (
    PathLike,
    TestkitPath,
    is_local,
    local_path,
    to_upath,
)

DEFAULT_DEFINITIONS_MODULE = "empiroar.testkit.dagster.definitions"
SETTINGS_FILENAME = "testkit.settings.yaml"
SETTINGS_FILE_ENV = "TESTKIT_SETTINGS_FILE"

ProvenanceSource = Literal["cli", "yaml", "env", "dotenv", "default", "derived"]

_settings: TestkitSettings | None = None
_active_settings_file: UPath | None = None

# Set only for the duration of TestkitSettings.isolated(). A ContextVar rather
# than a plain global so concurrent construction cannot observe another caller's
# isolation, and so the flag unwinds even if validation raises.
_isolate_sources: ContextVar[bool] = ContextVar("_isolate_sources", default=False)


def _expand(path: UPath) -> UPath:
    """Expand ``~`` for local paths, leaving object-storage URIs untouched.

    ``expanduser`` is meaningless for a bucket URI: there is no home directory
    to resolve against, and calling it on a remote flavour is a no-op at best.
    Guarding on locality keeps the intent explicit at every call site.
    """
    return path.expanduser() if is_local(path) else path


class PathsSettings(BaseModel):
    """Filesystem roots for testkit artifacts."""

    root: TestkitPath = Field(
        default_factory=lambda: to_upath(UPath.home() / ".empiroar_testkit"),
        description="Root directory for testkit state and derived artifact paths.",
    )
    storage_root: TestkitPath | None = Field(
        default=None,
        description="Root directory or object-storage URI for run outputs.",
    )
    history_store_root: TestkitPath | None = Field(
        default=None,
        description="Root directory or object-storage URI for the Delta history store.",
    )
    reference_cache_dir: TestkitPath | None = Field(
        default=None,
        description="Directory used to cache downloaded reference datasets.",
    )

    @field_validator("root", mode="before")
    @classmethod
    def _expand_root(cls, value: PathLike) -> UPath:
        return _expand(to_upath(value))

    @model_validator(mode="after")
    def derive_child_paths(self) -> Self:
        root = _expand(to_upath(self.root))
        object.__setattr__(self, "root", root)
        for field_name, segment in (
            ("storage_root", "storage"),
            ("history_store_root", "history_store"),
            ("reference_cache_dir", "reference_cache"),
        ):
            configured = getattr(self, field_name)
            derived = (
                root / segment if configured is None else _expand(to_upath(configured))
            )
            object.__setattr__(self, field_name, derived)
        return self


class ReferenceSettings(BaseModel):
    """Remote dataset download settings."""

    force_download: bool = Field(
        default=False,
        description="Download reference datasets even when a cached copy exists.",
    )
    gcs_bearer_token: str | None = Field(
        default=None,
        description="Bearer token used to download reference datasets from GCS.",
    )


class ProvidersSettings(BaseModel):
    """Declarative build-scoped extensions.

    ``definitions`` refs resolve to a ``TestkitDefinitions`` bundle that carries
    a whole distribution's contributions, so one line replaces the per-entity
    enumeration below. The remaining keys stay for one-off local additions.
    """

    definitions: list[str] = Field(
        default_factory=list,
        description="Import references for TestkitDefinitions provider bundles.",
    )
    cases: list[str] = Field(
        default_factory=list,
        description="Import references for additional test case providers.",
    )
    case_files: list[TestkitPath] = Field(
        default_factory=list,
        description="Paths to additional test case YAML files.",
    )
    strategies: list[str] = Field(
        default_factory=list,
        description="Import references for additional invocation strategies.",
    )
    checks: list[str] = Field(
        default_factory=list,
        description="Import references for additional check implementations.",
    )
    gwas_config_builders: dict[str, str] = Field(
        default_factory=dict,
        description="Named import references for GWAS configuration builders.",
    )
    readers: dict[str, str] = Field(
        default_factory=dict,
        description="Named import references for output readers.",
    )

    @field_validator("case_files", mode="before")
    @classmethod
    def _expand_case_files(cls, value: list[PathLike] | None) -> list[UPath]:
        if not value:
            return []
        return [_expand(to_upath(path)) for path in value]


class EmpiroarSettings(BaseModel):
    """Empiroar tool invocation and provenance defaults."""

    bin: str | None = Field(
        default=None,
        description="Path to the empiroar executable when using CLI invocation.",
    )
    mechanism: Literal["pyo3", "cli"] = Field(
        default="pyo3",
        description="Empiroar invocation mechanism.",
    )
    build_profile: str = Field(
        default="dev",
        description="Build profile recorded with test runs and baselines.",
    )
    commit: str = Field(
        default="",
        description="Git commit recorded for the empiroar build under test.",
    )
    version: str = Field(
        default="",
        description="Version recorded for the empiroar build under test.",
    )
    feature_flags: str = Field(
        default="",
        description="Feature flags recorded for the empiroar build under test.",
    )
    target: str = Field(
        default="",
        description="Compilation target recorded for the empiroar build under test.",
    )


class CatalogDatasetEntrySettings(BaseModel):
    """One authored dataset catalog row."""

    alias: str
    version: str = "v1"
    kind: Literal["file", "directory", "archive"] = "file"
    source: str | None = None

    @field_validator("alias", "version")
    @classmethod
    def _require_non_blank_identity(cls, value: str) -> str:
        return validate_dataset_identity_segment(value, field="alias or version")

    @field_validator("source")
    @classmethod
    def _require_non_blank_source(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("catalog dataset source must be non-blank when provided")
        return stripped


class CatalogSettings(BaseModel):
    """Settings-authored dataset catalog and default case bindings."""

    storage_prefix: str | None = Field(
        default=None,
        description="Base URI used to derive sources for catalog datasets.",
    )
    datasets: list[CatalogDatasetEntrySettings] = Field(
        default_factory=list,
        description="Dataset entries available to test cases.",
    )
    default_input_mapping: dict[str, str] = Field(
        default_factory=dict,
        description="Default case input slots mapped to catalog dataset references.",
    )

    @field_validator("storage_prefix")
    @classmethod
    def _normalize_storage_prefix(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("default_input_mapping")
    @classmethod
    def _validate_default_refs(cls, value: dict[str, str]) -> dict[str, str]:
        for slot, ref in value.items():
            if not slot.strip():
                raise ValueError("catalog default input slot names must be non-blank")
            _validate_dataset_ref(ref)
        return value

    @model_validator(mode="after")
    def _reject_duplicate_entries(self) -> Self:
        seen: set[tuple[str, str]] = set()
        for entry in self.datasets:
            key = (entry.alias, entry.version)
            if key in seen:
                raise ValueError(
                    f"duplicate catalog dataset entry {entry.alias!r}@{entry.version!r}"
                )
            seen.add(key)
        return self


def _validate_dataset_ref(spec: str) -> None:
    parts = spec.split("@")
    if len(parts) > 2 or any(not part.strip() for part in parts):
        raise ValueError(
            f"invalid dataset ref {spec!r}; expected 'alias' or 'alias@version'"
        )
    validate_dataset_identity_segment(parts[0], field="alias")
    if len(parts) == 2:
        validate_dataset_identity_segment(parts[1], field="version")


class TestkitSettings(BaseSettings):
    """Resolved testkit settings from all sources."""

    model_config = SettingsConfigDict(
        env_prefix="TESTKIT_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    paths: PathsSettings = Field(default_factory=PathsSettings)
    reference: ReferenceSettings = Field(default_factory=ReferenceSettings)
    empiroar: EmpiroarSettings = Field(default_factory=EmpiroarSettings)
    providers: ProvidersSettings = Field(default_factory=ProvidersSettings)
    catalog: CatalogSettings | None = Field(
        default=None,
        description="Optional settings-authored dataset catalog.",
    )

    @classmethod
    def isolated(cls, **values: Any) -> Self:
        """Build settings from ``values`` alone, consulting no ambient source.

        ``TestkitSettings(...)`` and ``TestkitSettings.model_validate({...})`` are
        *not* "validate what I passed": this is a ``BaseSettings``, so both run the
        full source pipeline in :meth:`settings_customise_sources` and merge the
        discovered ``testkit.settings.yaml``, the environment, and ``.env``
        underneath the supplied values -- per nested key, not per top-level block.
        A caller that passes ``providers={"strategies": [...]}`` therefore also
        inherits every ``providers`` key it did *not* pass, plus the whole
        ``catalog`` block, from whichever settings file happens to be discoverable.

        That bit for real: framework tests naming two strategy refs inherited the
        downstream e2e provider bundle from the repository-root settings file
        (pytest runs from the repository root) and collided with it. The leak had
        always been there and was merely invisible while the file and the test set
        the *same* key, where the higher-priority test value won outright.

        Use this wherever the point is to exercise specific settings --
        tests, and any caller parsing a settings document it has already read
        itself. Use ``TestkitSettings()`` when ambient discovery is the intent.

        Returns:
            Settings built from ``values`` and field defaults only.
        """
        token = _isolate_sources.set(True)
        try:
            return cls(**values)
        finally:
            _isolate_sources.reset(token)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        if _isolate_sources.get():
            # TestkitSettings.isolated(): the explicit values are the whole input.
            return (init_settings,)

        # Priority is highest-first: explicit settings, then the environment,
        # then the settings file. The environment has to outrank the file
        # because the committed `testkit.settings.yaml` is the same file CI
        # reads, and a job overrides the invocation mechanism, binary path, and
        # build profile per run through `TESTKIT_EMPIROAR__*`. With the file
        # ranked first those variables were silently dropped for every key the
        # file happened to set, while appearing to work for every key it
        # omitted.
        yaml_file = _active_settings_file or resolve_settings_file()
        sources: list[PydanticBaseSettingsSource] = [
            init_settings,
            env_settings,
            dotenv_settings,
        ]
        if yaml_file is not None and yaml_file.is_file():
            sources.append(
                YamlConfigSettingsSource(
                    settings_cls,
                    yaml_file=local_path(yaml_file, purpose="settings file"),
                )
            )
        return tuple(sources)


@dataclass(frozen=True, slots=True)
class FieldProvenance:
    value: Any
    source: ProvenanceSource


def _nested_settings_model(annotation: Any) -> type[BaseModel] | None:
    for candidate in (annotation, *get_args(annotation)):
        if isinstance(candidate, type) and issubclass(candidate, BaseModel):
            return candidate
    return None


def _schema_default(field: FieldInfo) -> Any:
    """Return a field's declared default, JSON-encoded, without validation.

    The reference documents what may be omitted from a settings document, so it
    has to report the *declared* default rather than whatever the model resolves
    to. Instantiating the section model would run its validators --
    ``PathsSettings.derive_child_paths`` rewrites an omitted ``storage_root``
    into an absolute machine-specific path -- and the reference would then claim
    a derived value where the schema says ``null``. Serialization still goes
    through the field's own annotation so ``TestkitPath`` renders as its URI
    string, matching ``settings show``.

    A field with no declared default reports ``None``: there is nothing for an
    author to omit, and the value must be supplied.
    """
    if field.is_required():
        return None
    default = field.get_default(call_default_factory=True)
    # rebuild_annotation() restores the ``Annotated`` metadata that FieldInfo
    # splits off, without which ``TestkitPath``'s serializer is lost and a UPath
    # dumps as its ``{path, protocol, storage_options}`` internals.
    return TypeAdapter(field.rebuild_annotation()).dump_python(default, mode="json")


def settings_reference() -> dict[str, dict[str, Any]]:
    """Describe settings-file arguments, defaults, and environment overrides."""
    env_prefix = str(TestkitSettings.model_config.get("env_prefix", ""))
    delimiter = str(TestkitSettings.model_config.get("env_nested_delimiter", "__"))
    reference: dict[str, dict[str, Any]] = {}

    for section_name, section_field in TestkitSettings.model_fields.items():
        section_model = _nested_settings_model(section_field.annotation)
        if section_model is None:
            continue
        if section_field.default is None:
            # An optional section (``catalog``) defaults to absent as a whole,
            # which is not the same as a section whose every child defaults.
            reference[section_name] = {
                "description": section_field.description or "",
                "default": None,
                "environment_variable": f"{env_prefix}{section_name}".upper(),
            }
        for field_name, field in section_model.model_fields.items():
            argument = f"{section_name}.{field_name}"
            reference[argument] = {
                "description": field.description or "",
                "default": _schema_default(field),
                "environment_variable": (
                    f"{env_prefix}{section_name}{delimiter}{field_name}".upper()
                ),
            }
    return reference


def project_root(settings_file: PathLike | None = None) -> UPath:
    """Return the directory containing the resolved settings file, else cwd."""
    resolved: UPath | None
    if settings_file is not None:
        resolved = _expand(to_upath(settings_file))
    else:
        resolved = _active_settings_file or resolve_settings_file()
    if resolved is not None:
        return resolved.parent
    return UPath.cwd()


def resolve_settings_file(*, cli_path: PathLike | None = None) -> UPath | None:
    """Discover ``testkit.settings.yaml`` using the locked resolution order."""
    if cli_path is not None:
        return _expand(to_upath(cli_path))
    if _active_settings_file is not None:
        return _active_settings_file
    if env_path := os.environ.get(SETTINGS_FILE_ENV, "").strip():
        return _expand(to_upath(env_path))
    cwd_candidate = UPath.cwd() / SETTINGS_FILENAME
    if cwd_candidate.is_file():
        return cwd_candidate
    home_candidate = UPath.home() / ".empiroar_testkit" / SETTINGS_FILENAME
    if home_candidate.is_file():
        return home_candidate
    return None


def get_settings() -> TestkitSettings:
    """Return the configured settings singleton."""
    global _settings
    if _settings is None:
        _settings = TestkitSettings()
    return _settings


def configure_settings(
    settings: TestkitSettings | None = None,
    *,
    settings_file: PathLike | None = None,
    **overrides: Any,
) -> TestkitSettings:
    """Replace or rebuild the settings singleton."""
    global _settings, _active_settings_file
    if settings_file is not None:
        _active_settings_file = _expand(to_upath(settings_file))
    if settings is not None:
        _settings = settings
        return settings
    if overrides:
        current = get_settings()
        _settings = current.model_copy(update=overrides)
        return _settings
    _settings = TestkitSettings()
    return _settings


def reset_settings() -> None:
    """Clear the settings singleton (for tests)."""
    global _settings, _active_settings_file
    _settings = None
    _active_settings_file = None


def _flatten_settings(settings: TestkitSettings) -> dict[str, Any]:
    # JSON mode renders UPath roots as their URI strings (see ``TestkitPath``),
    # keeping display and provenance comparison YAML/JSON-serializable.
    payload = settings.model_dump(mode="json")
    flat: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, dict):
            for nested_key, nested_value in value.items():
                flat[f"{key}.{nested_key}"] = nested_value
        else:
            flat[key] = value
    return flat


def _derived_path_flags(settings: TestkitSettings) -> dict[str, bool]:
    """Flag the ``paths`` children nobody set, which ``paths.root`` derived."""
    paths_fields = settings.paths.model_fields_set
    return {
        f"paths.{name}": name not in paths_fields
        for name in ("storage_root", "history_store_root", "reference_cache_dir")
    }


def _explicit_keys(payload: Mapping[str, Any]) -> set[str]:
    """Return the dotted keys a raw source payload actually supplies.

    Provenance cannot be decided by value equality alone: a layer that never
    mentions a key still "matches" it whenever the value it inherited from
    below happens to be equal. Reading the keys straight off the source payload
    separates "this layer set it" from "this layer agrees with it".
    """
    keys: set[str] = set()
    for section, value in payload.items():
        if isinstance(value, Mapping):
            for field_name in value:
                keys.add(f"{section}.{field_name}")
        else:
            keys.add(section)
    return keys


def _env_layer() -> tuple[dict[str, Any], set[str]]:
    """Build the environment layer over field defaults, with no file underneath."""
    payload = EnvSettingsSource(TestkitSettings)()
    return _flatten_settings(TestkitSettings.isolated(**payload)), _explicit_keys(
        payload
    )


def _yaml_layer(yaml_file: UPath) -> tuple[dict[str, Any], set[str]]:
    """Build the settings-file layer over field defaults, with no env on top."""
    payload = YamlConfigSettingsSource(
        TestkitSettings,
        yaml_file=local_path(yaml_file, purpose="settings file"),
    )()
    return _flatten_settings(TestkitSettings.isolated(**payload)), _explicit_keys(
        payload
    )


def settings_with_provenance() -> dict[str, FieldProvenance]:
    """Return resolved settings annotated with their winning source.

    Every comparison layer is built with :meth:`TestkitSettings.isolated` so it
    holds that one source over field defaults and nothing else. A bare
    ``TestkitSettings()`` instead re-runs the whole pipeline in
    ``settings_customise_sources`` and merges the discovered settings file and
    the environment underneath, which is what broke this function: the
    "defaults" baseline equalled the fully resolved config, so a cascade that
    tested ``default`` first matched every field and ``settings show
    --provenance`` reported ``default`` for a file it had in fact read.

    Credit needs both a layer that supplied the key and a value that survived,
    because value equality alone cannot separate "this layer set it" from "this
    layer happens to agree with what it inherited". ``cli`` is the residual: it
    is inferred from a resolved value that no ambient layer accounts for, since
    an override installed through :func:`configure_settings` leaves no marker on
    the model (``model_fields_set`` looks identical whether a nested value
    arrived from ``init``, the file, or the environment). One consequence worth
    knowing when reading the table: an explicit override that restates a field
    default is indistinguishable from the default and reports ``default``.
    """
    yaml_file = _active_settings_file or resolve_settings_file()

    default_flat = _flatten_settings(TestkitSettings.isolated())
    env_flat, env_keys = _env_layer()
    yaml_flat: dict[str, Any] = {}
    yaml_keys: set[str] = set()
    if yaml_file is not None and yaml_file.is_file():
        yaml_flat, yaml_keys = _yaml_layer(yaml_file)

    resolved = get_settings()
    resolved_flat = _flatten_settings(resolved)
    derived_flags = _derived_path_flags(resolved)

    provenance: dict[str, FieldProvenance] = {}
    for field_name, value in resolved_flat.items():
        # Highest precedence first, mirroring the real source order (env
        # outranks the file). A layer is credited only when it supplied the key
        # *and* its value survived, so a CLI override on top of either still
        # reports `cli`. `default` is checked last so a file restating a
        # default is still attributed to the file.
        source: ProvenanceSource
        if derived_flags.get(field_name):
            source = "derived"
        elif field_name in env_keys and value == env_flat.get(field_name):
            source = "env"
        elif field_name in yaml_keys and value == yaml_flat.get(field_name):
            source = "yaml"
        elif value == default_flat.get(field_name):
            source = "default"
        else:
            source = "cli"
        provenance[field_name] = FieldProvenance(value=value, source=source)
    return provenance


DEFAULT_DAGSTER_HOME = UPath.home() / ".empiroar_testkit" / "dagster"
DAGSTER_HOME = os.getenv("DAGSTER_HOME", str(DEFAULT_DAGSTER_HOME))
DAGSTER_CONFIG_FILENAME = "dagster.yaml"
DAGSTER_CONFIG_CONTENT = """\
telemetry:
  enabled: false
"""


WORKSPACE_FILENAME = "workspace.yaml"
WORKSPACE_CONTENT = """\
load_from:
  - python_module:
      module_name: empiroar.testkit.dagster.definitions
      attribute: defs
"""


def settings_as_env() -> dict[str, str]:
    """Export settings discovery hints for child processes."""
    env: dict[str, str] = {}
    settings_file = _active_settings_file or resolve_settings_file()
    if settings_file is not None:
        env[SETTINGS_FILE_ENV] = str(settings_file)
    return env


def starter_settings_yaml() -> str:
    """Return a commented starter ``testkit.settings.yaml``."""
    return """# testkit.settings.yaml
paths:
  root: ~/.empiroar_testkit
  # storage_root, history_store_root, reference_cache_dir derived if omitted

reference:
  force_download: false
  # gcs_bearer_token: prefer TESTKIT_REFERENCE__GCS_BEARER_TOKEN env

empiroar:
  bin: null
  mechanism: pyo3
  build_profile: dev
  commit: ""
  version: ""
  feature_flags: ""
  target: ""

providers: {}
  # cases:
  #   - my_project.cases:example_case
  # case_files:
  #   - cases/example.yaml

# catalog:
#   storage_prefix: s3://bucket/testkit/catalog
#   datasets:
#     - alias: genetic
#       version: v1
#       kind: directory
#   default_input_mapping:
#     genetic: genetic@v1
"""

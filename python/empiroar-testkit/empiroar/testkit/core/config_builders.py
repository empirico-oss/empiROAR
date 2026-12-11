"""Registry of per-tool config builders for invocation strategies."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Generic, TypeVar

from empiroar.core import GwasConfig

from empiroar.testkit.core.invokers import BuildContext

ParamsT = TypeVar("ParamsT")
ConfigT = TypeVar("ConfigT")

GwasConfigBuilder = Callable[[BuildContext, Any], Iterable[GwasConfig]]


class ConfigBuilderNotFoundError(LookupError):
    """Raised when a config builder name is not registered for a tool."""


@dataclass(frozen=True, slots=True)
class ConfigBuilderMetadata:
    axis_defaults: Mapping[str, str] = field(default_factory=dict)
    description: str = ""


@dataclass(frozen=True, slots=True)
class RegisteredConfigBuilder(Generic[ConfigT, ParamsT]):
    name: str
    tool: str
    builder: Callable[[BuildContext, ParamsT], Iterable[ConfigT]]
    metadata: ConfigBuilderMetadata = field(default_factory=ConfigBuilderMetadata)


@dataclass(frozen=True, slots=True)
class ConfigBuilderRegistry:
    """Registry of config builders keyed by (tool, name)."""

    _builders: dict[tuple[str, str], RegisteredConfigBuilder[Any, Any]] = field(
        default_factory=dict, repr=False, compare=False, init=False
    )

    def register_gwas(
        self,
        name: str,
        builder: GwasConfigBuilder,
        *,
        metadata: ConfigBuilderMetadata | None = None,
    ) -> ConfigBuilderRegistry:
        key = ("gwas", name)
        if key in self._builders:
            msg = f"gwas config builder {name!r} is already registered"
            raise ValueError(msg)
        self._builders[key] = RegisteredConfigBuilder(
            name=name,
            tool="gwas",
            builder=builder,
            metadata=metadata or ConfigBuilderMetadata(),
        )
        return self

    def resolve_gwas(self, name: str) -> RegisteredConfigBuilder[GwasConfig, Any]:
        key = ("gwas", name)
        if key not in self._builders:
            known = ", ".join(
                sorted(
                    registered.name
                    for registered in self._builders.values()
                    if registered.tool == "gwas"
                )
            )
            msg = f"unknown gwas config builder {name!r}; known gwas builders: {known}"
            raise ConfigBuilderNotFoundError(msg)
        return self._builders[key]


def register_gwas_config_builder(
    name: str,
    *,
    metadata: ConfigBuilderMetadata | None = None,
    registry: ConfigBuilderRegistry,
) -> Callable[[GwasConfigBuilder], GwasConfigBuilder]:
    """Decorator registering a GWAS config builder on a config-builder registry.

    The builder is registered on the supplied build-scoped or test-local registry.

    Usage:
        ```python
        @register_gwas_config_builder(
            "decorated_fixture",
            metadata=ConfigBuilderMetadata(description="test"),
        )
        def decorated_builder(ctx: BuildContext, params: object) -> Iterable[GwasConfig]:
            yield GwasConfig("/g", "/p", "/out")
        ```

    Args:
        name: The name of the builder.
        metadata: Additional metadata for the builder.
        registry: Target build-scoped registry.
    Returns:
        A decorator that registers the builder on the target registry.
    """

    def decorator(builder: GwasConfigBuilder) -> GwasConfigBuilder:
        registry.register_gwas(name, builder, metadata=metadata)
        return builder

    return decorator


def merge_axis_values(
    axis_values: Mapping[str, str],
    axis_defaults: Mapping[str, str],
) -> dict[str, str]:
    """Merge grid axis values with builder defaults (grid wins on conflict)."""
    return {**axis_defaults, **dict(axis_values)}


def build_context_with_merged_axes(
    ctx: BuildContext,
    axis_defaults: Mapping[str, str],
) -> BuildContext:
    """Return a context whose ``axis_values`` include builder defaults."""
    merged = merge_axis_values(ctx.axis_values, axis_defaults)
    new_config = dict(ctx.exe.config)
    new_config["axis_values"] = merged
    return replace(ctx, exe=replace(ctx.exe, config=new_config))

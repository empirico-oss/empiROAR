# Config builders

Config builders are named functions that assemble `GwasConfig` values for a
strategy that explicitly delegates configuration to a builder. They are
GWAS-only; use a [custom strategy](./custom-strategies.md) when the tool,
inputs, or execution shape itself changes.

No strategy shipped in this repository selects a config builder: the built-in `default` strategies read a typed `GwasConfig` from `ToolExecution.config`, and `PhenoAssocGridStrategy` builds its own config. The mechanism is for projects that define their own gwas strategy. A strategy stores a `config_builder` name on its row, and its `build_configs` resolves that name from `ctx.config_builders`, the build-scoped registry that provider resolution creates.

## Illustrative example (not shipped)

The names below (`MyGwasStrategy`, `my_pipeline`, `build_my_pipeline_gwas_config`) are fictional. The sketch shows how the pieces fit together:

```python
from collections.abc import Iterable
from dataclasses import dataclass
from typing import ClassVar

from empiroar.core import GwasConfig
from empiroar.testkit.core.invokers import (
    BaseGwasInvocationStrategy,
    BuildContext,
    ToolSpec,
)
from empiroar.testkit.core.primitives import OutputSpec
from empiroar.testkit.provider import TestkitDefinitions


def build_my_pipeline_gwas_config(ctx: BuildContext, params: object) -> Iterable[GwasConfig]:
    yield GwasConfig(ctx.upstream_path("genetic"), ctx.upstream_path("phenotype"), ctx.out_dir)


@dataclass(frozen=True, slots=True)
class MyGwasStrategy(BaseGwasInvocationStrategy):
    config_builder: str = "my_pipeline"

    spec: ClassVar[ToolSpec] = ToolSpec(
        tool="gwas",
        variant="my_gwas",
        inputs={"genetic": "$genetic", "phenotype": "$phenotype"},
        emits=(OutputSpec("gwas_results"),),
        reads_axes=frozenset(),
    )

    def build_configs(self, ctx: BuildContext) -> Iterable[GwasConfig]:
        name = ctx.exe.config["config_builder"]
        registered = ctx.config_builders.resolve_gwas(name)
        return registered.builder(ctx, ctx.exe.config.get("params"))


def project_provider() -> TestkitDefinitions:
    return TestkitDefinitions(
        strategies=(MyGwasStrategy,),
        gwas_config_builders={"my_pipeline": build_my_pipeline_gwas_config},
    )
```

Configure that bundle in `testkit.settings.yaml`:

```yaml
providers:
  definitions:
    - my_project.provider:project_provider
```

A YAML row can then select the strategy and, optionally, a different registered builder:

```yaml
- tool: gwas
  strategy: my_gwas
  config_builder: my_pipeline
  params: {}
```

A builder must accept `(ctx, params)`, return an iterable of `GwasConfig`, and support the input slots and axes declared by the selected strategy. Use `RegisteredConfigBuilder` when its `ConfigBuilderMetadata` is needed, for example to supply `axis_defaults` or a description. Grid axes are declared only by the selected strategy's `ToolSpec.reads_axes`:

```python
from empiroar.testkit.core.config_builders import ConfigBuilderMetadata, RegisteredConfigBuilder

TestkitDefinitions(
    gwas_config_builders={
        "my_pipeline": RegisteredConfigBuilder(
            name="my_pipeline",
            tool="gwas",
            builder=build_my_pipeline_gwas_config,
            metadata=ConfigBuilderMetadata(description="Project config builder"),
        ),
    },
)
```

## Programmatic builds

Provider resolution creates the build-scoped config-builder registry. The
normal definitions module does this automatically. If an advanced integration
builds definitions programmatically, resolve and pass the same plugins:

```python
from empiroar.testkit.plugins import resolve_plugins
from empiroar.testkit.dagster.definitions import build_definitions
from empiroar.testkit.settings import get_settings


settings = get_settings()
plugins = resolve_plugins(settings)
defs = build_definitions(settings, plugins)
```

This is required for a strategy such as the illustrative `MyGwasStrategy`, whose
`BuildContext` resolves its named builder from `plugins.config_builders`.

## Limitations

- Builder names are unique within resolved provider definitions.
- A provider cannot replace a builder contributed by another provider; those
  duplicate names fail resolution.
- A builder returns typed `GwasConfig` objects and should not invoke empiroar.
- `config_builder` selects configuration logic; it does not change the selected
  strategy's input shape. Use a custom strategy when that shape changes.

See [provider definition bundles](provider-definitions.md) for accepted bundle
field shapes and collision rules.

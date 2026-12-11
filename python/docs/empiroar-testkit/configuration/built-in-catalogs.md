# Repository E2E catalog

The core built-in catalog starts empty. The empiroar repository's catalog is declared in the root `testkit.settings.yaml`; loading the E2E provider does not add a package-global catalog.

The root settings file is the canonical source for aliases, versions, kinds, and explicit source URIs or paths. The E2E provider bundle supplies cases, strategies, and checks only.

## Current catalog

The repository ships one catalog dataset:

| Alias | Version | Kind | Source (relative to the root settings file) |
|-------|---------|------|---------------------------------------------|
| `e2e-vcf-cohort` | `v1` | `directory` | `tests/end_to_end_tests/data/inputs/vcf_fixtures` |

It is a three-shard plain-text VCF cohort: the same four samples in the same order, with disjoint spans. It is staged as a directory so a case can hand `--vcf-glob` a pattern over the whole cohort. The root settings declare no `default_input_mapping`, so a case binds the dataset to a slot itself, for example `datasets: {vcf_cohort: e2e-vcf-cohort@v1}`.

## Current source policy

The checked-in catalog uses explicit sources:

- Checked-in files use paths relative to the root settings file.
- File, directory, and archive behavior is declared with `kind`.

The settings-first model also supports convention rows under `storage_prefix`; see [Datasets and catalogs](datasets-and-catalogs.md).

## Use the reference case

From the repository root, the normal settings load the E2E provider bundle:

```yaml
providers:
  definitions:
    - empiroar.e2e.provider:e2e_provider
```

The shipped `pheno_assoc_grid_perf` case authors `datasets={}`: its strategy generates its own inputs, so it does not read `e2e-vcf-cohort@v1`. Use `testkit list` to see the four assets it expands to.

Do not load Python and YAML versions with the same case name; duplicate names fail definition building.

## Reuse versus project catalogs

Reuse the `e2e-vcf-cohort` alias only when running from this repository with its root settings or when reproducing the same catalog in another settings file. It is reference vocabulary, not a package-global dataset namespace.

For a new project, declare project-specific aliases in that project's `testkit.settings.yaml`:

```yaml
catalog:
  datasets:
    - alias: my-genotypes
      version: v1
      kind: directory
      source: data/project/genotypes
  default_input_mapping:
    genetic: my-genotypes@v1
```

The relative source resolves from the settings file directory. The alias `my-genotypes` is illustrative. See [Datasets and catalogs](datasets-and-catalogs.md) for convention sources, version ambiguity, caching, and overrides.

## Related docs

- [Datasets and catalogs](datasets-and-catalogs.md)
- [Settings reference](settings-reference.md)
- [Custom test cases](../authoring/custom-test-cases.md)

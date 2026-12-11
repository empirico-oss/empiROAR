# Datasets and catalogs

Test cases bind case-local slots such as `genetic` to catalog references such as `my-genotypes@v1`. Tool inputs use `$genetic`; at run time testkit resolves the reference to a local path and records the persisted provenance fields `id` and `version`.

Define the catalog in `testkit.settings.yaml`. If entries must be discovered
dynamically, generate that settings file before running testkit.

## Complete catalog example

```yaml
# testkit.settings.yaml
paths:
  root: ~/.empiroar_testkit/my-project

catalog:
  # Rows without source use:
  # s3://my-bucket/testkit/datasets/<alias>/<version>/
  storage_prefix: s3://my-bucket/testkit
  datasets:
    - alias: project-genetic
      version: v2
      kind: directory
    - alias: phenotype-table
      version: v1
      kind: file
      source: fixtures/phenotypes.parquet
    - alias: reference-offsets
      version: v4
      kind: archive
      source: s3://other-bucket/releases/offsets-v4.tar.gz
  default_input_mapping:
    genetic: project-genetic@v2
    phenotype: phenotype-table@v1
    offsets: reference-offsets@v4
```

`storage_prefix` is optional when every row has an explicit `source`. `catalog` itself is optional, so projects without datasets remain valid. Empty `datasets` and `default_input_mapping` collections are also valid.

Relative local `source` and `storage_prefix` values resolve from the directory containing the active settings file, not the current working directory. Remote sources support `s3://` and `gs://`; absolute local paths are retained.

Each row supports:

| Field | Default | Meaning |
|-------|---------|---------|
| `alias` | Required | Non-blank in-memory catalog name. |
| `version` | `v1` | Non-blank version. |
| `kind` | `file` | `file`, `directory`, or `archive`. |
| `source` | Convention source | Explicit local path or complete S3/GCS URI. |

Duplicate `(alias, version)` rows fail settings validation. A row without `source` also fails conversion when `storage_prefix` is absent.

## Slots and defaults

A case may author its complete slot map:

```yaml
datasets:
  genetic: project-genetic@v2
  phenotype: phenotype-table@v1
```

Or it may opt into `catalog.default_input_mapping` by authoring an empty map:

```yaml
datasets: {}
```

An empty map is the only deferred-default sentinel. Testkit replaces it with the complete default mapping before asset expansion and then validates required strategy slots. A non-empty case mapping is complete as written; defaults are not merged into it.

## Identity and references

In memory, catalog entries are identified by the exact tuple `(alias, version)`. The registry can therefore contain multiple versions of one alias.

- `project-genetic@v2` resolves only that exact tuple.
- `project-genetic` resolves when exactly one version of that alias is registered.
- An unversioned reference with multiple registered versions raises `AmbiguousVersionError` and lists the sorted available versions. Testkit never chooses a latest or default version implicitly.
- A missing exact or unversioned reference raises `DatasetCatalogEntryNotFoundError`.

Use `alias` for the in-memory `DatasetRef` and `DatasetCatalogEntry` APIs. Persisted run and baseline data intentionally retain `dataset_id`, `id`, and `datasets_json` field names; string references remain `alias` or `alias@version`.

## Explicit and convention sources

Supplying `source` selects explicit mode. Omitting it selects convention mode and composes:

```text
{storage_prefix}/datasets/{alias}/{version}/
```

Source mode is retained as catalog metadata. It is not inferred from a trailing slash.

### Explicit sources

| Kind | Local source | Remote source |
|------|--------------|---------------|
| `file` | Existing path is used in place. | Exact object is downloaded to `{reference_cache_dir}/{version}/{alias}/{source_basename}`. |
| `directory` | Existing directory is used in place. | Exact prefix is synchronized below `{reference_cache_dir}/{version}/{alias}/{source_basename}`, preserving its relative tree. |
| `archive` | Existing archive path is used in place without extraction. | Exact archive object is downloaded and extracted at `{reference_cache_dir}/{version}/{alias}/{source_basename}`. |

### Convention sources

| Kind | Discovery and result |
|------|----------------------|
| `file` | The convention prefix must contain exactly one direct file and no nested payload. Local files are returned in place; remote files are downloaded to `{reference_cache_dir}/{version}/{alias}/{basename}`. |
| `directory` | The prefix must be non-empty and may contain nested files. A local directory is returned in place; a remote tree is synchronized to `{reference_cache_dir}/{version}/{alias}`. |
| `archive` | The prefix must contain exactly one direct `.tar.gz` object and no sidecars or nested payload. It is extracted to `{reference_cache_dir}/{version}/{alias}` for both local and remote sources. |

Object-store directory marker objects are ignored. File and archive discovery fails closed for zero, multiple, or nested candidates instead of guessing a payload. The repository's root `testkit.settings.yaml` declares its one dataset with an explicit local `source`.

## Cache behavior

Remote sources and convention local archives use `paths.reference_cache_dir`. Existing completed cache paths are reused when `reference.force_download` is `false`. With `force_download: true`, testkit rebuilds through sibling staging and atomic replacement; a failed refresh preserves the prior completed cache.

Other local sources are used in place and are not copied into the cache. In particular, an explicit local archive is returned as an archive path, while a convention local archive is extracted into the cache.

## Overrides

Resolution first selects a catalog tuple, then applies path overrides in this order:

1. Resource-level `local_overrides`, exact `alias@version` key first and alias key second.
2. `TESTKIT_DATASETS__<ALIAS>`, when set and non-empty.
3. The selected entry's explicit or convention source behavior.

Overrides return the supplied local path directly and bypass source discovery, kind handling, downloads, and caching. They do not add catalog entries or change exact/ambiguous version selection.

`TESTKIT_DATASETS__<ALIAS>` is intentionally alias-only and shadows every registered version of that alias. The alias is uppercased and punctuation is retained:

```bash
env 'TESTKIT_DATASETS__PROJECT-GENETIC=/mnt/fixtures/genetic.roar' \
  testkit run --in-process --select "case:my_case"
```

There is no version-specific environment syntax. The removed top-level dataset-path fallback is not supported.

## Dynamically generated catalogs

Settings are the catalog-authoring API. Generate a settings file before running
testkit when catalog entries must be discovered dynamically; providers do not
mutate a process-global catalog. Keep generated entries in the same `catalog`
shape shown above so `testkit settings validate` checks them before definitions
are built.

Catalog identity remains the exact `(alias, version)` tuple. Multiple versions
of one alias may coexist, but duplicate exact tuples in settings are rejected.

## How paths reach tools

When a tool input starts with `$`, testkit looks up the slot in the case `datasets` map, resolves its catalog reference, passes the local path to the tool, and records provenance:

```json
{
  "genetic": {
    "id": "project-genetic",
    "version": "v2"
  }
}
```

Inputs beginning with `@` are upstream tool outputs and are not resolved through the dataset catalog.

## Related docs

- [Settings reference](settings-reference.md)
- [Repository E2E catalog](built-in-catalogs.md)
- [Tool wiring](../authoring/tool-wiring.md)
- [Troubleshooting](../getting-started/troubleshooting.md)

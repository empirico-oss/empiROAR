The **experimental** subgraph is where prototype analyses live. Its crates are absent from the `empiroar` library's default features, so a Rust consumer of the facade opts in per prototype (`--features causal-inference`) and compiles nothing otherwise. `empiroar-cli` is the deliberate exception: `experimental` is in its *default* set, so the shipped binary, image, and wheels carry the prototypes — cargo features never reach someone installing a wheel. Presence in `empiroar --help` is therefore not a stability signal, which is why prototypes are intended to sit under a nested `empiroar experimental <analysis>` group rather than beside `gwas` and `ld`. The full contract is in `empiroar-experimental`'s crate docs; the rule that matters here is that **nothing outside the boundary may depend on a crate inside it** — only review catches a violation. Verify it by dependency graph rather than by build output, which cached builds make unreadable: `cargo tree -p empiroar -e normal` must contain no crate from this subgraph, while `cargo tree -p empiroar --features causal-inference -e normal` and `cargo tree -p empiroar-cli -e normal` must both contain it.

`empiroar-sumstats` stays *outside* the boundary on purpose: the stable `empiroar-ld` (`ld_clump::pvalues::ParquetPValueSource`) and `empiroar-gwas` consume it alongside `empiroar-causal-inference`, and a stable subcommand must not reach into experimental code.

`empiroar-causal-inference` is driven by `empiroar experimental mr`, the only **nested** command group in the CLI — every other subcommand is flat. Arg mapping and the assembly of `PairwiseMrInputs` (the panel, `AlleleHarmonizer`, `IdentityLdSource`, `SelectorChain::keep_all()`, optional `P`, optional instrument allowlist) live in the facade at `cli/commands/experimental_mr.rs`, and reach the prototype through `empiroar_experimental::causal_inference::*` rather than a direct dependency — the facade deliberately has no edge to a crate inside the boundary.

It remains sparse as a method suite: one estimator (IVW-FE), one selector (`KeepAllSelector` — the `InstrumentSelector` seam still has no production implementor), and `IdentityLdSource` as the only `LdMatrixSource` — configured-correct rather than a stub, since no shipped method sets `requires_ld` and no matrix is built.

Instrument *restriction* is therefore all read-side, in `runner/exposure.rs` between the discovery scan and the candidate load: `--instrument-p-threshold` as a `VariantFilter`, plus the externally supplied `--instrument-allowlist` (`src/instrument_allowlist.rs`). Both are pre-filters recorded as run parameters rather than per-variant `ExclusionReason` rows, because rows are built per *pair* (`build_instrument_rows`, inside `fit_pair`) and would cost one row per excluded variant per outcome while saving no read. A computed rule that needs candidate data — Steiger, weak-instrument, LD pruning — is what the selector seam is for, and would pay for its rows.

Test layering, which is deliberate: `empiroar-causal-inference/tests/causal_runner.rs` injects fakes to assert read counts and pre-compaction staged-file counts (things a process cannot observe); `empiroar/tests/experimental_mr_cli.rs` covers parsed args through to written tables; the Python case covers the real binary.

It is also the one crate that expects **several entry points**, one per analysis topology rather than one runner with a mode field — the shape `empiroar-ld` already has (`run_ld_prune`, `run_ld_clump`) and `empiroar-convert` (`run_convert`, and `run_export` re-exported from `empiroar-vcf`). `run_pairwise_mr` is the first; the multi-environment and network seams are separate topologies and get their own, sharing `CausalRunConfig`, the sink, the ledger, and the metadata writer. A method whose kind this stage cannot drive is refused by name of the stage that will.

`empiroar-parquet` sits *below* `empiroar-runtime` deliberately: `resource_profile` writes parquet, so homing the shared write primitives in `empiroar-results` (which depends on `runtime` under `otel`) would have been a cycle. `empiroar-results` depends on `empiroar-parquet` for `PartitionedSchema` and `ParquetWriteOptions`; the staging engine still drives `ArrowWriter` directly for its per-batch local writes rather than going through `write_parquet_table`.

## Foundational crates

### `empiroar-core`
Dependency-free primitives for genetic data representation and pure computation.
- `genetic_utils` — `ETXRoaringGenotype` genotype model
- `chromosome` — chromosome ordering and variant-id parsing helpers
- `variant_id` — pure `chr:pos:ref:alt` parsing (position extraction, etc.)
- `variant_alleles` — `VariantAlleles`: stored roar `ref`/`alt` labels, verbatim, no case folding
- `roaring_bit_counts` — pure LD metrics, allele counts, Fisher-exact inputs (no I/O)
- `phenotype` — `PhenotypeBitmap`, `BinaryPhenotypeEncoding`, `PhenotypeColumnType`
- `genotype_calling` — the format-agnostic hard-call kernel: `HardCall`,
  `collapse_by_alt_count`, `floored_argmax`, `diploid_genotype_alleles`; the
  dosage rule, `nearest_dosage`, sits in `hard_call_rule` beside the
  `--hard-calls` choice it serves. Every format's decoder reduces its own
  evidence to the same four states, and a second copy of that arithmetic is
  how two formats come to disagree. **Ploidy is a parameter, never an
  assumption**, and no function here reads a policy struct — callers pass
  values, so a VCF-only knob cannot come to gate a BGEN decode

### `empiroar-regression`
Composable, genotype-agnostic regression and correlation primitives. No workspace deps at all (`ndarray`/`statrs`/`libm` only), and deliberately no run-error or telemetry dependency — consumers map `RegressionError` into their own taxonomies.
- `ols` — `ols_solve`, `coefficient_inference`, `covariate_residualize` (one Cholesky per pair, not three)
- `logistic` — `logistic_irls`, `logistic_coefficient_inference`
- `correlation` — `pearson`, `partial_correlation` (Frisch-Waugh)
- All entry points take array views and never take ownership

### `empiroar-settings`
Pure parsing and layered resolution of the process settings: the versioned,
explicitly selected YAML document plus a **supplied** environment map and
explicit caller values resolve into one provenance-bearing snapshot
(`explicit > env > YAML > default`, every field a `Sourced<T>`). No workspace
deps (`serde_yaml_ng` and `num_cpus` only), and no process-global *resources*:
it never writes the environment, installs a logger, or builds a Rayon
pool, Tokio runtime, or BLAS policy — entry points capture the environment and
own all application (`empiroar`'s resolver entry helpers and `blas` owner, the
runtime's logging, storage's accepted policy and lazy runtime). The one
process-global value it owns is the recorded immutable **process selection**
(`selection` module): captured inputs (frozen env, explicit selector, typed
overrides) plus their configure-time snapshot, a pure data record whose
recording and retrieval initialize nothing — the shared owner the facade and
the stable PyO3 extension read instead of any private registry; selections are
replaced, never reset, and each later resolution reloads the selected file
against the frozen env. Its `README.md` is the standing
field/precedence/alias contract; `empiroar-runtime` and `empiroar-storage`
consume its `Sourced` types for the checked budgets, and the facade plus
`pyo3-empiroar` expose the typed snapshot (`pyo3-empiroar`'s
`configure_process_settings` records into the shared owner).
`pyo3-empiroar-simulation` also depends on it directly, but only for the pure
resolution stages: it never records or reads a process selection — each
simulation call resolves the current environment and settings file and
accepts the resulting policy into its own, separately linked storage owner.
Domain crates reach it only as a dev-dependency (budget-contract tests).

### `empiroar-storage`
Unified filesystem and object-store abstraction.
- `StorageBackend` trait with local, in-memory, and GCS backends
- Partition scanning, `WriteMode`, and work-filter utilities for partitioned output
- `write_admission` — `WriteModeSupport::admit`: a domain declares which optional
  modes its output plan supports and admits the requested mode once at its entry,
  before any input is read. `AdmittedWritePlan<P>` is the only way to obtain an
  admitted plan; shared helpers keep taking the bare `WriteMode` via `mode()`
- `fileset` — `FilesetPublisher`: several files published as one set, commit
  member last; `begin_replacing` deletes the old commit member before the new
  companions land
- `shard_reader` — `ShardHandle` and `RangeReader`: `Read + Seek` over one input
  shard, local or remote, so a format decoder never learns whether its bytes came
  from a file or from ranged GETs. Format-agnostic on purpose (it knows nothing
  about variants); `RemoteAccess` selects ranged reads or staging to local disk
- `output_spool` — a `Write + Seek` sink that becomes an object on `finish`, for a
  writer that must patch its own header yet target an object store. Buffered, and
  `BufWriter`'s `Seek` flushes first, so a header patch lands where it means to

### `empiroar-parquet`
Shared parquet-write primitives. A leaf crate: `arrow`, `parquet`, `log`, and `empiroar-storage` only, so it is reachable from every write site without a cycle.
- `options` — `ParquetWriteOptions` / `ParquetCompression` / `DictionaryPolicy`; compression and schema-derived column encodings for every write site (default ZSTD-3)
- `table_write` — `write_parquet_table`: one fully materialized table, one file, one partition directory; `prepare_parquet_table` splits the write-mode preflight out so callers with an expensive batch build it only when the write is not skipped
- `parallel_sink` — `ParallelParquetSink`: one `ArrowWriter` behind a `Mutex` for many concurrent producers streaming into a single file
- `schema` — `PartitionedSchema`: the in-file schema, the Hive-path partition columns, and the full row schema when a table declares one
- `batch` — `record_batch_by_name`: assemble a `RecordBatch` by column name rather than position

### `empiroar-results`
Generic partitioned result sinks: staging to local disk plus parallel per-partition compaction into one file per partition on any `StorageBackend`. Record-type agnostic, so GWAS, meta, and pheno-assoc share one staging/consolidation engine.
- `record` — `ArrowResultRecord` (schema, writer props, partition values, batch materialization) and the `ResultsRepository` sink trait; `verify_schema_alignment` is the per-implementor conformance check
- `staging` — `StagingResultsRepository`, background writer thread, `CompactionRequest`
- `partition_config` — `PartitionConfig` and its validation against `partition_columns::ALL`

### `empiroar-sumstats`

- `source` — `SumstatSource` (two read paths: `scan` for discovery, `load` for full rows) and the `VariantFilter` a source is *asked* about so it can prune Hive partitions and row groups before opening a file
- `row` — `SumstatRow`, `VariantPValue`, `TestType`, `EffectScale`
- `alleles` — `Allele` / `AllelePair`, complementation and palindrome detection
- `columns` — the expected-column contracts and projections for empiroar GWAS and meta-analysis parquet
- `mapped_source` — `MappedParquetSumstatSource`, the column-mapped reader over arbitrary or Hive-partitioned parquet that backs `ld-clump --gwas-results`/`--parquet-results`. Chromosome and grouping labels come from the file body when present, else from the Hive path segment.
- `parquet_source` — `GwasParquetSumstatSource`, the reader over an empiroar GWAS Hive tree: partition pruning by `chrom=`, row-group skipping by `position` / `p_value` statistics, and the canonicalization (alleles from the CPRA id, log-odds-ratio SE from the 2x2 cells for Fisher's exact, effect-allele frequency from the allele counts) that lets estimators assume weightable rows

Depends on `empiroar-genotype-io` for `ParquetFileLoader` alone, which hides the local-file versus object-store split behind one `open_builder`. Deliberately **not** on `empiroar-gwas`: that crate carries BLAS/MKL and sits above this one, which is why the GWAS column names are declared here and pinned against `gwas_results_schema()` by a guard test in the `empiroar` facade. The reverse edge exists: `empiroar-gwas` depends on this crate so meta replay and conditional-loci discovery share [`SumstatError::MissingColumns`] with the other GWAS readers.

### `empiroar-identity`
Sample and variant identity, selection plans, and phenotype loading.
- `sample_utils`, `variant_utils`, `variant_selection_plan`, `sample_set_config`
- `phenotype_io` — parquet/polars phenotype loaders (types live in `empiroar-core`)
- `phenotype_classification`

### `empiroar-runtime`
Run lifecycle, logging, telemetry, and resource profiling.
- `run_errors`, `run_metadata` (run-id, machine info, resource summaries)
- `logging` (one subscriber; formatted lines tee into a session worker; the OTEL layer shares its single filter when built with `otel`), `run_log` (the per-run session; `run_log/segments` uploads a cloud log in numbered parts while the run is open), `resource_profile`
- `telemetry` and `span_block!` / OTEL macros behind the `otel` feature

## I/O and repository crates

### `empiroar-genotype-io`
Genotype read/write: parquet roar format, repositories, and PLINK integration.
- `parquet_utils`, `genotype_call_serialization`, `genetic_entity_repo` (`GenotypeRepository`, `ParquetGenotypeRepository`)
- `parquet_utils::chromosome_write_plan` — `plan_chromosome_writes` (one listing
  per chromosome) and `commit_replacing` (commit, then remove what an overwrite
  replaced). The one planner and commit for every writer of a roar dataset:
  convert ingest, the roar rewrite, concat, and burden
- `plink` module (folds `plink_utils` + `plink_export`)
- `agg_burdens` — gene burden aggregation over genotype parquet; admits its
  write mode and surveys the output before aggregating
- `variant_row_filter` — filter trait injected by convert/variant-ops (avoids upward deps)
- `sample_selection` — `SampleSelection`: resolve include/exclude lists against the
  stored cohort once, then re-index bitmaps into the exported cohort's own space
- `sidecar` — sidecar naming, `SidecarPolicy`, `SourceFingerprint`, and the
  load/store discipline shared by every format with a row-anchor cache. Format
  crates own their own anchor types; only the envelope is shared
- `cohort` — `CohortShard`, `CohortLayout`, and the one-cohort invariants (same
  samples in the same order, disjoint spans). Errors are *values*, so each format
  names a remedy its own users can act on
- `export_calls` — `ExportCalls`, the decoded-for-export bitmaps. VCF and BGEN
  must emit canonical REF/ALT, so neither may read the stored bitmaps directly;
  `--to plink` deliberately stays out, because a `.bim` carries its own A1/A2
- Binary: `generate_missing50_fixture`

### `empiroar-repos`
Phenotype/covariate repositories and cross-input sample intersection.
- `phenotype_repo`, `covariate_repo`
- `sample_intersection` — `SampleIntersectionBuilder`, `GlobalSampleIntersection`, `PhenotypeSampleCounts`, `InputSampleCounts`

## Subcommand crates

Each domain crate exposes config structs and `run(config)` entry points. CLI arg mapping lives in the `empiroar` facade `cli` module.

### `empiroar-gwas`
Genome-wide association studies (streaming, chunked analysis). Carries BLAS/MKL deps.
- Statistical methods: fast FE, Firth, GLM, SPA, score logistic regression
- `results_repo` (`gwas_results_schema`), `staging_results_repo`
- Features: `meta-debug-timing`, `otel`

### `empiroar-wgr`
Whole-genome regression — LOCO offset generation via ridge regression. Carries BLAS/MKL deps.
- `loco_generator`, `runner` (`make_wgr_schema`), preprocessing, fold I/O
- Absorbs WGR sample-intersection orchestration (depends on `empiroar-repos`, not `gwas`)

### `empiroar-variant-ops`
Variant QC and filtering (tightly coupled cluster).
- `variant_qc`, `variant_qc_timing`, `variant_filter`, `convert_filters`
- `variant_qc_cli_policy` — shared CLI variant-QC policy resolution (used by GWAS and LD)
- `ConvertVariantFilter` implements `genotype-io`'s `VariantRowFilter`
- Feature: `qc-debug-timing`

### `empiroar-convert`
Dataset format conversion orchestration.
- `convert_input_staging`, `optimize_layout`
- `run_convert` resolves a `ConvertOutputPlan` and admits the write mode once,
  before anything is opened; `export_target` checks every export's files before
  its input is read. The public `execute_roar_*` export and rewrite entries
  delegate to `run_convert`
- `vcf_ingest` — the `--from vcf` orchestration (plan, wrap, write, ingest report)
- `binary_ingest` / `sharded_write` — the run shape and the per-chromosome
  fan-out every binary-format ingest shares. A new `--from` writes the seam, not
  another copy of it; `vcf_ingest` predates the seam for the run shape and is the
  one path that still inlines it
- `trees_ingest` — the `--from trees` orchestration, and **the only ingest behind
  a feature**. `empiroar-trees` is an optional dependency enabled by
  `empiroar-convert/trees`, off by default because this crate is in
  `empiroar-cli`'s default set and `tskit` would otherwise put eight vendored C
  translation units and a `bindgen`/`libclang` build requirement into every
  release binary, image and wheel. `empiroar-simulation` enables it, so the
  `empiroar[simulation]` wheel has the direction and the CLI does not. The
  `--from trees` *clap variant* is deliberately ungated — a gated variant would
  make `cargo xtask codegen --check` pass or fail by build configuration — so a
  build without the feature parses the value and refuses the run by name
- Re-exports `empiroar-vcf` as `empiroar_convert::vcf`, so the facade and an
  embedder need one dependency rather than two
- Backs the `convert` CLI subcommand in every direction: PLINK, VCF, BGEN, PGEN,
  trees and roar in; PLINK, VCF, BGEN, PGEN, TSV and roar out. `--from trees` is the
  one direction a default build does not carry — see `trees_ingest` above, and
  `empiroar-cli`'s `trees` feature for the switch that turns it on

### `empiroar-vcf`
VCF/BCF read and write over `noodles`. No `htslib`, no C toolchain.
- Implements `GenotypeBatchSource` verbatim, so the parquet writer never learns
  that VCF exists and no ROAR format version changes
- `semantics` — the GT/DS/GP decode table, the multiallelic splitter, and the
  ploidy/half-call/symbolic-ALT/unknown-contig policies. **The one module where a
  wrong answer is a silently wrong scientific result**; its test table is the spec
- `index` — the `<shard>.roaridx` row-anchor sidecar. Anchors and counts are in
  *emitted-row* space, not VCF-line space, because a multiallelic site splits into
  N rows. Its fingerprint covers the decode policy, not just the file bytes
- `plan` — glob expansion plus the pre-write cohort invariants (one sample set in
  one order, disjoint spans, canonical shard order). Opens shards through
  `empiroar_storage::shard_reader`, which is where the byte-level reader lives —
  it never knew what a variant was, so it is not this crate's to own
- `write` / `export` — the `--to vcf` direction: `VariantSink` over plain VCF,
  bgzipped VCF, or BCF, chosen by extension
- `reference_check` — report-only REF validation. VCF REF/ALT are authoritative,
  so this crate never touches `AlleleAligner` (which also means no crate cycle)

### `empiroar-bgen`
BGEN read and write. No `noodles`, no C toolchain.
- Implements `GenotypeBatchSource` verbatim, so the parquet writer never learns
  that BGEN exists and no ROAR format version changes
- `spec` — the container framing: header flags, sample-identifier block, variant
  identifying data, and `GenotypeBlockFraming`. **The block-length rules differ
  per (layout, codec) in ways that desynchronise a scanner rather than failing
  it** — layout 1 uncompressed has no length prefix at all, and layout 2's `C`
  counts the `D` field it precedes
- `semantics` — the probability→hard-call table, the colex genotype ordering, and
  the LSB-first bit reader. **The one module where a wrong answer is a silently
  wrong scientific result**; its test table is the spec, and its literals come
  from the specification rather than from this code
- `decode` — one pass per variant per ALT, writing straight into the three
  bitmaps; nothing allocates per sample
- `scan` — the `<shard>.roaridx` row-anchor sidecar. Anchors and counts are in
  *emitted-row* space, because a K-allele site splits into K-1 rows. An anchor
  can land mid-site, and `alt_to_skip` is what keeps every later ordinal from
  resolving one row off. Its fingerprint covers the decode policy, not just the
  file bytes
- `plan` — glob expansion, the shared cohort invariants, and the sample-identity
  question (embedded, or an Oxford `.sample` whose cross-shard order is *assumed*)
- `write` / `export` — the `--to bgen` direction. Layout 2 with embedded
  identifiers, seeking back to patch the variant count on finish
- `sample_file` — the Oxford `.sample` companion

### `empiroar-pgen`
PLINK 2 PGEN read and write. No `noodles`, no `pgenlib`, no C toolchain.
- Implements `GenotypeBatchSource` verbatim, so the parquet writer never learns
  that PGEN exists and no ROAR format version changes
- **No sidecar, and this is the structural difference from VCF and BGEN.** A
  PGEN header carries the byte offset of every 65,536-variant block plus the
  type and length of every record, so the index is *read* rather than built and
  a `.roaridx` would cache what the file already ships. Nothing here touches
  `empiroar_genotype_io::sidecar`
- `spec` — magic, storage modes, record types, difflist geometry, and **the two
  two-bit tables**. PLINK 1 numbers hom-REF `3` and double-ALT `0`; PGEN numbers
  them `0` and `2`, and a PGEN in storage mode `0x01` *is* a PLINK 1 body, so
  both live here as separate functions. Sharing one is how every homozygote in a
  file silently inverts
- `header` — the container header and the record index. Offsets are summed
  within a variant block rather than stored per variant: eight bytes each would
  be 320 MB for the specification's own 40-million-variant example against five
  for the types and lengths. Also the single choke point for every refusal, so
  an unrepresentable track is reported before any part file is written
- `semantics` / `decode` — the difflist reader and the main-track encodings
  (raw, 1-bit, LD, inverted LD, difflist-outside). **The one module where a
  wrong answer is a silently wrong scientific result**
- **Records are not independent.** An LD-compressed record patches the most
  recent *non*-LD record, which may sit in the previous chromosome, so one file
  must be served by one `Arc<PgenGenotypeSource>` shared across the
  per-chromosome fan-out rather than split by it
- `pvar` / `psam` — the PLINK 2 text companions, streamed rather than slurped
- `encode` / `index_builder` — the write-side mirrors of `decode` and `header`.
  `encode` picks the smallest legal encoding per record, driven off the roaring
  bitmaps directly, since a difflist *is* the ascending sample indices outside
  one category. **A record can be smaller than raw and still illegal**: the
  format caps a difflist at `N/8` standalone and `N/16 - 1` inside a 1-bit
  record, and only `plink2 --validate` catches a violation — the decode is
  perfect either way. Both caps were measured against plink2.
- `write` / `export` — the `--to pgen` direction: mode `0x10`,
  published as a three-object fileset through `empiroar_storage::fileset`

### `empiroar-trees`
msprime/tskit tree-sequence read. A **stable** format crate beside `empiroar-vcf`,
`empiroar-bgen` and `empiroar-pgen`, outside the experimental boundary and stable in
the same sense they are. Unlike them it is not toolchain-free: `tskit` vendors eight C
translation units and runs `bindgen`, which needs libclang on the build host, which is
why `empiroar-convert`'s edge to it is optional and off by default.
- Implements `GenotypeBatchSource` verbatim, so the parquet writer never learns
  that a tree sequence exists and no ROAR format version changes
- `trees` — the only module that touches tskit. It encapsulates three behavioural
  quirks of tskit 0.16.3 (`Tree::samples` under `SAMPLE_LISTS`,
  `tree_iterator_at_position`, and `Tree::roots()` being permanently *empty* under
  `NO_SAMPLE_COUNTS`, since root tracking lives entirely behind the sample-count
  option) that would otherwise have to be handled correctly at every call site, and
  asserts against all three
- `plan` — decides *what* rows exist, from the site, mutation, node and individual
  tables alone. **No genotype is decoded to produce it**, which is what lets the
  writer be told a chromosome's row count before the first row exists even though a
  `.trees` file is a forward cursor. Carries a fingerprint, so two passes that plan
  different rows is an error rather than a silently misaligned dataset
- `plan::isolation` — `IsolationCandidates`: which sample nodes *could* be
  isolated, from one pass over the edge table summing each sample node's
  parent-edge coverage. A node has at most one parent at any position, so the sum
  is exactly the measure of the region where it has ancestry, and a node short of
  the sequence length is a candidate. Computed **once per tree sequence** —
  coverage is a property of the whole coordinate space — so `PlannedCohort` owns it
  and shares it behind an `Arc` as it does `SampleColumns`, and it is a timed step
  of its own. Resolved per *tree*, cached on the cursor's tree index. A fully
  coalesced run yields no candidates and the whole path is one emptiness check per
  row; asking every sample at every site would be the `O(num_samples)` cost this
  crate exists to avoid
- `decode` — the carrier walk. **Nothing is `O(num_samples)` per site**: the only
  primitive is the sample list below a mutation's node, so peak memory is flat in
  the number of sites by construction. `ts.genotype_matrix()` is never called.
  `missings` is **not** always empty: a sample *isolated* over a
  tree's interval (no parent and no children, tskit's own term) inherited nothing,
  so it is uncalled rather than hom-ref, and **either** haplotype isolated makes
  the individual missing — the same rule `empiroar-vcf`'s `HalfCallPolicy` applies
  to a `./1`, so the missing column is *removed* from `hets` and `encoded_homs`
  rather than merely added. Unconditional, with no policy flag: tskit's default is
  `isolated_as_missing`, hom-ref for a sample with no ancestry is a fabricated
  call, and a second code path is a second thing to get wrong. Distinct from
  `empiroar-simulation`'s `add_missingness`, which *simulates* absence of data over
  an already-written dataset; this is absence of ancestry in the input
- `source` — random-access windows over a plan. `next_batch` is called concurrently
  and out of order from a rayon pool, so it pools one cursor per (thread,
  chromosome) and seeks it *forward*; building a fresh tree per window is
  `O(num_nodes)` each time and asymptotically wrong at cohort scale
- `reference_report` — the fingerprinted hand-off between the two passes of a
  reference-aligned ingest. Drawing and writing the reference is
  `empiroar-simulation`'s (generated data); what the report fingerprints is a plan,
  which is this crate's
- `fixtures` — behind a non-default feature, the only module that *builds* tskit
  tables rather than reading them
- `plan::cohort` — `ChromLayout` and `PlannedCohort`: load a `.trees` file and plan
  every chromosome a layout declares, once. Both consumers need exactly this and
  nothing more, and sharing one `PlannedCohort` is what lets a reference pass and
  an ingest walk identical rows by construction rather than by a check
- **Deliberately no edge to `empiroar-convert`.** Convert depends on the format
  crates and none of them depends back; `--from trees` needs `convert -> trees`, so
  a reader living inside `empiroar-simulation` — which depends on convert — could
  only have been reached by closing a cycle. Two crates consume it directly today:
  `empiroar-convert` behind its `trees` feature, and `empiroar-simulation`
  unconditionally. Verify the gate by dependency graph rather than by build output:
  `cargo tree -p empiroar-cli -e normal | grep -c tskit` must be `0`, while
  `cargo tree -p empiroar-cli --features trees -e normal | grep -c tskit` and
  `cargo tree -p empiroar-simulation -e normal | grep -c tskit` must not be

### `empiroar-ld`
Linkage disequilibrium engines (window LD report, LD-prune, LD-clump). No BLAS/MKL deps.
- `packed_dense` — dense bit-plane / missing-bitset SIMD kernels
- `ld_prune`, `ld_clump`, `parquet_ld` — streaming prune/clump/window-LD engines
- `ld_stream` — shared decode/QC/pack pipeline between engines
- `ld-prune` kept-set agreement is specified in `ld_prune/sweep.rs` and checked against the `plink` binary
- Backs `ld`, `ld-prune`, and `ld-clump` CLI subcommands (arg mapping stays in the facade)
- Binaries: `ld_runtime_runner`, `generate_missing_injection_fixture`
- Examples: `ld_*` microbenches under `examples/`

### `empiroar-genetic-utils`
Population-genetic analyses over roar datasets. Carries BLAS/MKL deps.
- `run`, `solver`, `gram`, `normalize`, `loadings` — PCA numerically equivalent to Hail's `hwe_normalized_pca`, computed via the sample×sample Gram matrix
- `grm` — standardized GRM (GCTA `--make-grm-alg 0` / SAIGE), sparse (screen + refine) or dense, plus the GCTA/MatrixMarket/SAIGE text and binary emitters
- `king` — KING-robust (Manichaikul 2010) pairwise kinship. Filtered table/cutoff scans combine dense bit planes with sparse genotype-indicator products in bounded stripes. `tests/end_to_end_tests/king/` compares the Parquet output with raw genotype counts and released `plink2 --make-king-table` output.
- `projection` — project new samples onto existing loadings
- `parquet_output` — the one shared `prepare_sample_set_table` / `write_prepared_sample_set_table` pair all PCA/GRM/KING/projection parquet writes go through; the preflight runs before each batch is materialized

### `empiroar-pheno-analysis`
Phenotype-phenotype analyses (family crate). Backs the `pheno-assoc` subcommand.
- `pheno_assoc` — covariate-adjusted regression plus correlation per (predictor, response, sample_set); `pheno_assoc_results_schema`, `PhenoAssocResult` (an `ArrowResultRecord`)
- `pheno_common` — analysis-agnostic loading, normalization, sample intersection, error taxonomy, and result writing shared by future analyses
- `correlation` — the correlation primitive over `empiroar-regression`
- Partition columns (`sample_set_id`, `response_id`) live in the Hive path only, as for GWAS and meta: `pheno_assoc_results_schema()` is the logical row exported to Python, `pheno_assoc_physical_schema()` is what lands in the file

## Experimental crates

Prototype analyses, opt-in per the boundary described under "Rust crate layout". Result schemas, method identifiers, `analysis_type` discriminants, and entry-point names may change or be withdrawn with no deprecation cycle, and a prototype may be removed rather than deprecated.

### `empiroar-experimental`
The opt-in door. Holds no code of its own: one optional dependency and one feature per prototype, re-exported as `empiroar::experimental::<analysis>`. It exists so each prototype keeps its own crate, dependency set, and tests while the `empiroar` facade gains a single optional edge instead of one per prototype, and so the stability contract has one home. Its own `default` enables every prototype — that is what makes `cargo test --workspace` compile the re-exports — and the facade pins `default-features = false` so consumers never inherit it.

Adding a prototype: its own crate, one optional dep and one feature here, a matching per-prototype feature on `empiroar` (enabling its internal `_experimental-boundary` marker plus this crate's feature), and one entry on `empiroar`'s `experimental` umbrella — unless the prototype's dependencies would be unacceptable in a release artifact, which is the one reason to leave it off the umbrella (`simulation` does, for tskit's C toolchain). Nothing else — no `cfg` edit in `empiroar/src/lib.rs` (its `pub use` is gated on the marker, which every per-prototype feature enables) and no change to `empiroar-cli` (its `experimental` forwards to the umbrella).

### `empiroar-burden`

Backs `empiroar experimental burden`. It resolves `BurdenConfig` and delegates streaming aggregation and ROAR output to `empiroar-genotype-io`'s `agg_burdens`.

### `empiroar-sample`

Backs `empiroar experimental sample`. It selects variants using a seeded hash, then delegates the ROAR rewrite to `empiroar-variant-ops`. The shared writer and the `SampleProvenance` stored in dataset catalogs stay in `empiroar-variant-ops`.

### `empiroar-causal-inference`

Mendelian randomization and causal networks from summary statistics plus LD.

- `fanout` — `ExposureWorkUnit` / `InstrumentHarmonizer`: the exposure-major shape that keeps sumstats loads and LD builds O(K) instead of O(K squared)
- `screen` — `PairScreen`: the only seam that reduces the *pair* count, consulted before the outcome load. Ships disabled with no default threshold
- `instruments`, `estimator`, `network`, `registry` — selection rules, the three estimator seams, and the method table
- `harmonize` — `AlleleHarmonizer`: aligns each pair onto a common effect allele and reports whether the result points away from ALT, which is the condition for negating a variant's row and column in the LD matrix
- `ld_source` — `LdMatrixSource` and `IdentityLdSource`. See the crate docs: LD is a seam with no measuring implementor, and no shipped method sets `requires_ld`
- `results` — `mr_results`, `mr_instruments`, `causal_network`, all partitioned on `outcome_id` alone
- `runner` — `run_pairwise_mr(&CausalRunConfig, &PairwiseMrConfig, &PairwiseMrInputs)`: rayon over exposures only, rows batched per outcome partition via `empiroar_results::partition_batch`, `ErrorLedger` keyed on the *exposure* (a per-pair work unit would be O(K squared) map entries), and `validate_trait_ids` over the ids the plan writes as the single pre-compute choke point
- `runner::pairs` — `PairPolicy`: full grid, a named exposure set against a named outcome set, or an explicit pair list. The only lever that shrinks the pair count *before* any statistic is consulted, so it composes with `screen` rather than competing. A cross product resolves to an O(K) plan — materializing one pair list would reintroduce the O(K squared) footprint the crate is built to avoid — and rows are bucketed on the plan's own outcome axis, not the panel

### `empiroar-simulation`

Synthetic cohorts from an msprime/tskit tree sequence. Since the reader lives in `empiroar-trees`, what is left here is the part that is genuinely a prototype: *generating* data, and composing the steps that consume it.

- `reference` — `policy` picks which sites are made alt-major, `fasta` writes the `.fasta`/`.fai` pair. The minority of alt-major sites exist so the alignment path is genuinely exercised: they become `VariantOrientation::Swapped` by going through the real aligner rather than through an allele flip reimplemented here. The fingerprinted hand-off between the two passes is `empiroar_trees::reference_report`, because what it fingerprints is a plan
- `missingness` — the seeded, reproducible mask. Its cost is the number of genotypes actually masked, not the cohort size, for the same reason nothing in the read path is `O(num_samples)` per site
- `align` — the write stack for the missingness *rewrite* alone. Deliberately not folded into convert: a mask is destructive over an ordinary `.roar` dataset, so a `convert --inject-missingness` would be one typo away from corrupting a real cohort
- `pipeline` — composes `reference_from_tree`, `trees_to_roar` and `add_missingness` over one shared `PlannedCohort`, and is the crate's entire public entry surface. It holds **no conversion logic**: `trees_to_roar` is a projection onto a `ConvertConfig` plus a call into `empiroar-convert`'s `--from trees` ingest, so the trees path reaches the same aligner, minor encoding, per-chromosome fan-out and metadata commit as `--from pgen`
- **Reading the tree sequence is not here**, and this crate is why. It depends on `empiroar-convert` (with `features = ["trees"]`, which is what gives the wheel the direction the CLI does not ship), so a reader living here could only have been reached by closing a cycle — see `empiroar-trees`
- **Not reachable from `empiroar-cli`.** Its entry points are driven by `pyo3-empiroar-simulation`, a separate extension module in a separate wheel installed as the `empiroar[simulation]` extra, which reaches them through `empiroar-experimental` rather than by depending on this crate directly. That is also why the facade's `simulation` feature sits off the `experimental` umbrella
- `fixtures` is forwarded from `empiroar-trees`, not owned. `tests/genotype_oracle.rs` stays here with the ingest it drives: it decodes the same `.trees` file a second way (a bottom-up walk over `Tree::parents`) and so reaches tskit directly rather than through the reader it is checking. Its external counterpart, against tskit's own VCF writer, is `tests/trees_reference_oracle/`

## Top-level crates

### `empiroar`
Minimal SDK adapter and shared CLI/Python driver library. Downstream consumers (`empiroar-cli`, `pyo3-empiroar`) depend on this crate, not the binary.
- `cli` — clap `*Args`, `embed_defaults`, `*_config_from_args`, one named embed entry per command (each entry point owns its run-log session and dispatches through `tool_execution`; a pinned run id travels on `args.annotations.run_id`), `run_python_subcommand`, `run`/`prepare_run_from_argv`/`run_from_argv`, and the checked resource owners (`settings::resolve_and_init_logging`, `common::configure_thread_pool_checked`, `blas::configure_blas_policy_checked`, `empiroar_storage::configure_storage_policy` — accepted at every entry funnel, with the runtime itself still built lazily on the first remote acquisition)
- `logging`, `run_log`, `RunId` — runtime helpers re-exported from `empiroar-runtime`
- `telemetry` — behind the `otel` feature
- Narrow pyo3 adapter re-exports: `storage`, `genotype_parquet_write`, `gwas`, `wgr`
- Feature-gated subcommands: `gwas`, `wgr`, `convert`, `variant-qc`, `sample-qc`, `variant-filter`, `ld`, `pca`, `pheno-analysis` — all in `default`; `mkl` and `otel` are separate features
- `convert-trees` (`convert` plus `empiroar-convert/trees`, for `convert --from trees`) is **not** in `default`, and is declared here rather than left to `--features empiroar-convert/trees` because cargo accepts `dep/feature` syntax only for a package's *direct* dependencies — without this line the gate has no switch a binary build can reach
- `experimental` (the umbrella) and the per-prototype features (`causal-inference`, `simulation`) are deliberately **not** in `default`. `simulation` is the one prototype deliberately left *off* the umbrella too: `empiroar-cli` ships `experimental` in its default set, so an umbrella entry would compile tskit into every release artifact for a prototype reached only through `pyo3-empiroar-simulation`. Fold it in when it grows a CLI subcommand, not before. `_experimental-boundary` is an internal marker every prototype feature enables so `lib.rs`'s `cfg` never names a prototype; do not enable it directly
- Internal CLI code imports domain crates directly (`empiroar-gwas`, `empiroar-ld`, etc.); do not add new root-level re-exports

### `empiroar-cli`
Thin binary crate (`empiroar` executable). `main.rs` + clap dispatch only; all logic lives in `empiroar`.
- Per-subcommand Cargo features gate optional deps and `Commands` variants (`gwas`, `wgr`, `convert`, `variant-qc`, `variant-filter`, `ld`, `otel`)
- `trees` forwards to `empiroar/convert-trees` and is **not** in `default`: it is the only switch that makes `convert --from trees` reachable from a built binary, and leaving it off keeps tskit's vendored C and its libclang build requirement out of every release binary, image and wheel. Nothing is out of reach of a non-Rust user as a result — the `empiroar[simulation]` extra enables the feature on its own dependency
- `experimental` **is** in this crate's `default`, unlike the `empiroar` library's — the release binary, image, and wheels carry the prototypes because cargo features never reach a wheel installer. Opting out is `--no-default-features` plus the subcommands wanted

### `pyo3-empiroar`
PyO3 bindings for Python. Depends on the `empiroar` facade (not `empiroar-cli`). Associated Python code lives in `python/empiroar`.

### `pyo3-empiroar-simulation`
PyO3 bindings for `empiroar-simulation`, as its own extension module (`empiroar.simulation._simulation`) in its own wheel, installed as the `empiroar[simulation]` extra. Associated Python code lives in `python/empiroar-simulation`.
- Depends on `empiroar-experimental` with `default-features = false`, **not** on `empiroar-simulation` directly: the boundary rule is that the door is the sanctioned way in. Not through the `empiroar` facade either, which does not compile with `default-features = false` (its `cli::args` assumes `convert`), so routing through it would put gwas, wgr, ld and MKL into a wheel whose only entry points are three tree-sequence operations
- A separate distribution that the `simulation` extra pulls in, rather than code inside the `empiroar` wheel. It does **not** declare Python msprime (GPLv3) or tskit: those are how a caller *authors* a `.trees` file, and listing them would fail `pip-licenses --fail-on=GPL`. The extra is still absent from `all` because `all` is the integration set, not because it pulls a simulator

## Supporting crates

### `openblas-src-shim`
Workspace `[patch.crates-io]` replacement for `openblas-src`. On macOS links Apple Accelerate; on Linux aarch64 builds with the `static` feature (what `ndarray-linalg`'s `openblas-static` enables downstream) links the checksum-pinned static OpenBLAS/LAPACK, gfortran and gcc archives provisioned by `.github/actions/provision-arm-blas` out of `OPENBLAS_LIB_DIR` — refusing with a remedy when that contract is violated; every other target falls through to system OpenBLAS. Required for `ndarray-linalg` on non-MKL targets. The provisioned components' license notices live in `.github/actions/provision-arm-blas/THIRD_PARTY_NOTICES.md` and, for the distributed wheel and Docker image, in the repository-root `THIRD_PARTY_NOTICES.md`.

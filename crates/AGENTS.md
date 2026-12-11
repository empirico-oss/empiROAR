## Rust best practices
- When dealing with matrices and vectors perfer views instead of cloning
- Optimize for cpu cache, simd, and vectorization where possible
- perfer rayon parallelization where appropriate instead of iteration when the underlying work unit can be expensive and it makes sense to parallelize and incur rayon overhead
- Prefer keeping APIs simple and to delete and replace code instead of creating complex branches of logic with different variations of a method.
- Avoid duplicate identity caches across collaborator boundaries. If two structs both track the same identity (for example, which phenotypes are loaded), unify into a single value object owned by one of them and have the other ask for the view. Two sources of truth invite drift bugs that only surface in rare combinations.
- Prefer only exporting the minimal public API surface area in `lib.rs` files for a given crate. If a symbol is not relied on by another crate in the repo, do not export it in `lib.rs`.

## Rust build tips
- Build/test individual crates: `cargo build -p <crate>`, `cargo test -p <crate>` (debug; use `-j 2` if MKL linking OOMs)
- Build minimal CLI: `cargo build -p empiroar-cli --no-default-features --features <subcommand>`
- Build full CLI: `cargo build -p empiroar-cli --all-features`. That includes `test-hooks`, whose env-driven holds and faults never belong in a shipped binary. Without them: `cargo build -p empiroar-cli --features otel` (`just build-otel`), plus any other non-default feature by name (for example `trees`).
- Test-hooks CLI for subprocess tests (`gwas_sigterm`, the phenotype-slice resume tests): `cargo build -p empiroar-cli --features otel,test-hooks --bin empiroar`
- Integration tests are distributed per owning crate under each crate's `tests/` directory
- Convenience test command: `cargo et` / `cargo etg` (see `.cargo/config.toml` aliases).
- CLI argv renderers and direct PyO3 configs are generated from `crates/empiroar/src/cli/args.rs`; adding a flag requires no hand-written argv change. The generated all-field clap round-trip test enforces `parse(render(args)) == args` for every Args-bearing command.

## Rust rules

### Avoid `--release`
- Run `cargo build` and `cargo test` without --release tag to save time

### Keep public API sufaces of crates minimal
- only export symbols that are relied on by other crates
- prefer `mod` over `pub mod`

### Keep test fixtures and function within test blocks
- fixture functions used only to set up test state should marked with `#[cfg(test)]` and localized to the tests that they are called, if possible

## Crate layout

Dependencies flow downward: foundational crates have no upward edges; subcommand crates sit above I/O and repositories; the SDK facade and CLI binary sit at the top.

### Generating layout digraph
When working across multiple crates use `cargo depgraph --workspace-only` to understand dependencies between crates in the project.

### Per-crate context
Before editing a crate you have not worked in, load `agents/docs/crate-context/crate-context.md`. It covers per-crate responsibilities, the experimental boundary rule, and format-reader invariants.

Hard constraint (only caught in review): nothing outside the experimental boundary may depend on a crate inside it. The context doc explains the sanctioned door.

## Result schemas

- **GWAS**: `empiroar-gwas` → `results_repo::gwas_results_schema` (`GwasResultRecord` in Python); `gwas_physical_schema()` is the in-file subset
- **WGR**: `empiroar-wgr` → `runner::make_wgr_schema` (`WgrResultRecord` in Python); `wgr_partitioned_schema()` splits it into file and path columns
- **Meta**: `empiroar-gwas` → `meta::result_record::meta_results_schema` / `meta_physical_schema`
- **Pheno-assoc**: `empiroar-pheno-analysis` → `pheno_assoc_results_schema`

Each `ArrowResultRecord` implementor pins its schema against its own batch materialization with `empiroar_results::verify_schema_alignment`; the Rust↔Python side is `python/empiroar/tests/test_schema_alignment.py`.

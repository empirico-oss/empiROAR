# `empiroar-settings` — process settings contract

User-facing behavior (selecting a document, fields, logging migration, inspection, BLAS policy) is documented in [Configuration](../../docs/user-guide/configuration.md#process-settings). This README is the contributor contract: the purity rules, provenance vocabulary and truth tables the crate tests pin.

Status: the standing contract of the `empiroar-settings` crate and its
consumers. Every name below is the shipped contract, and the crate's tests
enforce these tables row by row. Where a table says "named error", the crate's
error taxonomy names the field/section, both competing values where applicable,
and their provenance (the `IncompatibleRoarFormatVersion` style: name the
problem and the remedy). The truth tables here are the cases the table-driven
resolver tests must keep exercising.

## Scope and resolution model

One optional, explicitly selected, versioned YAML document, a captured environment
map, and explicit caller input resolve into one immutable, provenance-bearing process
snapshot. The crate is a pure resolver:

- it never writes environment variables, installs a logger, or constructs a Rayon
  pool, Tokio runtime, or BLAS policy;
- it receives a **supplied** environment map — entry points capture the process
  environment and choose the settings file; the crate parses the explicitly selected
  document separately from pure field resolution, so both stay independently testable;
- `null` for any field — including optional ones such as `logging.file` — is a named
  error, never "unset at this layer";
- every count is validated positive **before** any pool/runtime creation;
- explicit, environment, and YAML logging levels use the same root-only grammar.

Layering is `explicit > environment > YAML > default`.

Each field is `Sourced<T>`: the value plus a source, one of
`explicit | env(name) | yaml(path, key) | default | derived`. Fields that nothing
supplies still carry a documented default source. Environment provenance records
the canonical variable name. The provenance vocabulary uses `explicit` (covering
CLI flags and Python caller input) rather than the testkit resolver's `cli`; the
testkit resolver stays separate and its documents are never merged into this one.

## Field, environment, default, precedence table

One row per YAML key and environment input. Canonical values are strictly validated.

| Field (YAML key) | Type | Environment input | Default when nothing supplies | Precedence (highest → lowest) | Provenance labels |
|---|---|---|---|---|---|
| `version` (document gate, not a field) | integer, exactly `1` | — (document-only) | none: required in a selected file; a run with no selected file has no document and needs no version | — | — |
| `runtime.threads` | positive integer | `EMPIROAR_THREADS` | `num_cpus::get()` (`default`) | explicit `--threads` / generated Python `threads` > env > YAML > default | `explicit`, `env`, `yaml`, `default` |
| `runtime.storage_workers` | positive integer | `EMPIROAR_STORAGE_WORKERS` | `max(1, effective runtime.threads)` (`derived`); the only derived field, no hidden cap | explicit > env > YAML > derived | `explicit`, `env`, `yaml`, `derived` |
| `blas.threads` | positive integer or `auto` | `EMPIROAR_BLAS_THREADS`; applicable backend inputs `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` (only where the compiled target supports them) are conflict-checked, not layered | `auto` (`default`) | explicit > env > YAML > default; a canonical value disagreeing with an applicable backend input is a named error, never a silent choice | `explicit`, `env`, `yaml`, `default` |
| `logging.level` | [Unified Rust/Python root level](#logging-level) | `EMPIROAR_LOG_LEVEL` | `INFO` normal, `WARNING` quiet (`default`) | explicit > env > YAML > default | `explicit`, `env`, `yaml`, `default` |
| `logging.format` | enum `plain \| json` (strict lowercase) | `EMPIROAR_LOG_FORMAT` | `plain` (`default`) | explicit > env > YAML > default | `explicit`, `env`, `yaml`, `default` |
| `logging.target` | enum `stderr \| stdout` (strict lowercase) | `EMPIROAR_LOG_TARGET` | `stderr` (`default`) | explicit > env > YAML > default | `explicit`, `env`, `yaml`, `default` |
| `logging.file` | filesystem path, optional | `EMPIROAR_LOG_FILE` | unset: no file tee (`default`); the separate live `logs/` run log is enabled by default | explicit > env > YAML > default | `explicit`, `env`, `yaml`, `default` |
| *(document selection, not a settings field)* | path | selector `--settings FILE` (CLI/PyO3 argv) and `EMPIROAR_SETTINGS_FILE`; Python passes an explicit path via its settings API | no file: env-only resolution | explicit `--settings` > `EMPIROAR_SETTINGS_FILE` > no file; an empty selector at either layer is a named error | — |

Not in this document, ever: `tools`, `packages`, `datasets`, and any unknown key or
section — all are named errors so the format can expand intentionally. Testkit and
workflows settings documents are never merged or implicitly included.

## Document selection and version rules

File selection happens in the entry point; the crate parses whatever document was
explicitly selected. The selector precedence, the `version: 1` gate and the
no-discovery rule are described in
[Selecting a settings document](../../docs/user-guide/configuration.md#selecting-a-settings-document).
Every row of those rules is a named error or a load in the resolver tests: an
empty selector at either layer, a missing explicit path (never a fallback to the
env selector), and a missing, newer, non-integer or `null` version. `--settings`
is a root, `global = true` flag like `--threads`, and accepts no `-` or empty
value.

## Empty-string handling

| Input | Empty string means |
|---|---|
| `EMPIROAR_LOG_FILE` | unset: YAML may still supply the path; per-run `logs/` output is unaffected |
| `EMPIROAR_LOG_LEVEL`, `EMPIROAR_LOG_FORMAT`, `EMPIROAR_LOG_TARGET`, `EMPIROAR_THREADS`, `EMPIROAR_STORAGE_WORKERS`, `EMPIROAR_BLAS_THREADS` | named error: empty canonical typed level/count/format/target values are rejected |
| `EMPIROAR_SETTINGS_FILE` / `--settings` | named error: empty selector |

## Logging level

The snapshot carries one normalized `logging.level` value and one source.
Explicit caller input (`log_level` in Python), `EMPIROAR_LOG_LEVEL`, and YAML
`logging.level` accept a single root level, trimmed and case-insensitive.
`WARN` normalizes to `WARNING`; `FATAL` normalizes to `CRITICAL`. The
[level-mapping table](../../docs/user-guide/configuration.md#logging-levels) defines
the Rust and Python thresholds, including `TRACE` (Python `DEBUG`) and `OFF`
(both suppressed). Process `NOTSET` and module directives are validation
errors. A Python-only override on `get_logger(log_level=...)` remains
independent and still supports `NOTSET`.

`EMPIROAR_RUST_LOG`, `RUST_LOG`, `LOG_FORMAT`, and `LOG_TARGET` are ignored,
regardless of their contents or the presence of canonical inputs. See
[Migrating logging settings](../../docs/user-guide/configuration.md#migrating-logging-settings)
for replacements.

## Quiet initialization

Quiet is a request parameter that changes the default `logging.level` for
run resolution. Python's `get_logger()` settings query uses the normal default.

| Value source | Value | Normal init | Quiet init |
|---|---|---|---|
| default (nothing supplies) | — | `INFO` | `WARNING` |
| any explicit/env/YAML source | e.g. `DEBUG` | `DEBUG` | `DEBUG` |

## `logging.file` unset behavior

| Tier | State | Outcome |
|---|---|---|
| explicit (caller) | set | that path |
| `EMPIROAR_LOG_FILE` | non-empty | that path |
| `EMPIROAR_LOG_FILE` | empty string | no value from this tier; resolution continues to YAML or the default |
| YAML `logging.file` | set | that path |
| YAML `logging.file` | `null` | named error — `null` is never "unset" |
| nothing | — | no file tee; every run still writes its live `logs/` run log beside the output (a separate per-run product, not the process file tee) |

Explicit and YAML paths must contain at least one non-whitespace character. Empty or
whitespace-only explicit values fail by `logging.file`; YAML values fail by section and
field. The environment's empty-as-unset behavior remains the compatibility exception.

An explicitly resolved file from any tier is the process file tee (one per process,
conflict-checked on later requests). Per-run output lives in `{output}/logs/` and is
written live while the run is open, on success, failure, and cancellation alike.

## Derived storage worker budget

`runtime.storage_workers` is the only cross-field derivation:

| Tier | Effective value | Provenance |
|---|---|---|
| explicit caller value | that value, validated positive | `explicit` |
| `EMPIROAR_STORAGE_WORKERS` | that value | `env(EMPIROAR_STORAGE_WORKERS)` |
| YAML `runtime.storage_workers` | that value | `yaml(<path>, runtime.storage_workers)` |
| none of the above | `max(1, effective runtime.threads)` | `derived` |

Rules: no hidden cap (GWAS compaction's 16-worker cap is a separate purpose-specific
cap and is untouched by this derivation). The effective `runtime.threads` feeding the
derivation is itself resolved through its full chain (explicit `--threads`/config
`threads` > `EMPIROAR_THREADS` > YAML > `num_cpus::get()`). Storage policy
acceptance (owned by `empiroar-storage`) happens once per process at a
composition root — an entry-point preflight, an SDK setup call, or the
simulation extension's own root — and is a side-effect-free record; the
shared Tokio runtime is built lazily from the accepted policy on the first
remote acquisition, so a local-only run constructs no runtime. Nothing below
a composition root selects a policy: every remote path — including the
helpers that once passed a literal `1` — consumes the same accepted policy,
so no incidental first remote call silently sizes the pool. A later
acceptance with a **different** budget is a named failure before work starts,
reporting both counts and their safe source labels.

## BLAS threads policy

`blas.threads` is a validated, backend-aware policy (positive integer or `auto`,
default `auto`). The crate only resolves it; the resource-owning layer
(`crates/empiroar/src/blas.rs`) computes and verifies the effective value
before the first applicable BLAS operation. Default `auto` is one inner BLAS
thread for every BLAS-capable operation wherever the backend can verify a
count; Rayon owns analysis parallelism.
The published page states only the default:
[BLAS threading policy](../../docs/user-guide/configuration.md#blas-threading-policy).
The per-backend matrix lives in
[`crates/empiroar/src/blas.rs`](../empiroar/src/blas.rs).

Contract rules the resolver tests pin:

- An explicit count (any tier) must be set and verified by the backend, else a
  named error carries the backend remedy; a post-import environment write is never
  accepted as proof.
- `EMPIROAR_BLAS_THREADS` and YAML `blas.threads` are canonical. An applicable
  backend input (`MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
  `VECLIB_MAXIMUM_THREADS`, target-dependent) that disagrees with them is a named
  error, never a silent choice.
- On sequential-MKL targets the effective capability is one thread; never claim
  WGR has multithreaded BLAS there. Default `auto` is also one inner thread on
  every other backend that can verify a count, so WGR and GWAS agree.
- A later request that would change an already-applied policy is a conflict,
  not a silent reconfiguration. Default `auto` does not do that across
  operations.
- Generic inputs `BLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `BLIS_NUM_THREADS` stay
  unrecognized on every target: `OMP_NUM_THREADS` is only OpenBLAS's third
  environment fallback, `BLAS_NUM_THREADS` is read by no linked backend, and no
  target links BLIS (the linked-backend branches are in
  [`crates/empiroar/src/blas.rs`](../empiroar/src/blas.rs); those names are
  never consulted — see `EnvMap` and `APPLICABLE_BACKEND_THREAD_INPUTS` in
  [`resolver.rs`](src/resolver.rs)).
- Commands that cannot call BLAS never claim policy, so `convert` followed by GWAS
  under defaults is valid.

## Process-global resource ownership and lifecycle

- Process-global *resources* — installed logger, Rayon pool, storage Tokio
  runtime (its accepted policy and the runtime itself), BLAS policy — are owned
  by the entry point or resource-owning crate, never by `empiroar-settings`.
  Inspecting a snapshot initializes none of them.
- The one process-global value this crate owns is the recorded **process
  selection** (`src/selection.rs`): an immutable record of the captured
  environment, the explicit selector, the typed explicit overrides, and the
  configure-time resolved snapshot. Recording and retrieving it initialize no
  resource and perform no I/O; the getter returns already-recorded data. The
  record is the single registry the stable PyO3 extension reads, so the Rust
  facade and the stable PyO3 extension read one owner inside their
  native ownership boundary. The simulation extension never reads it: it
  resolves the current environment and settings file on each call and accepts
  the resulting policy into its own, separately linked storage owner. A
  recorded selection is replaced, never reset;
  replacement leaves an earlier selection and its snapshot immutable, and every
  later resolution re-reads the selected file against the frozen environment.
- Equivalent effective resource values from different sources are idempotent:
  comparison is on effective values, never on which layer supplied them.
- An incompatible later request for an already-initialized resource reports the
  resource, the initialized and requested values, and safe-to-display source labels
  **before** work begins — and never terminates embedded Python (a logging
  config-build failure is returned as an error rather than calling `process::exit`).
- An equivalent later request for an already-initialized logging configuration is
  idempotent (a process may reapply the same configuration); an incompatible
  process-wide logging request must not quietly overwrite a prior one.
- Embedded Python: module import initializes nothing (logger, pool, and storage stay
  unset); explicit `configure` can select/validate before the first native run,
  otherwise the first native run resolves. The storage runtime stays lazy until the
  first remote operation. A BLAS library may already be loaded at import, so an early
  settings call is not guaranteed to precede backend thread freezing on env-only
  backends.
- Each CLI process and each workflows/Batch child resolves its own snapshot; there is
  no implicit YAML shipping to children and no child snapshot equivalence.

## Existing test inventory

Tests that cover the contract above:

- `crates/empiroar-settings/tests/` — precedence, provenance, validation,
  ignored legacy environment inputs, and normal and quiet defaults.
- `crates/empiroar-runtime/src/logging/tests.rs` — native logging initialization,
  process conflicts, and file appender behavior.
- `crates/empiroar-storage/src/backend.rs` `#[cfg(test)]` — the pure
  equal-ok/different-error decision tests, plus the process-global lifecycle in
  `tests/storage_runtime_lifecycle.rs`, isolated from the shared runtime.
- `python/empiroar/tests/test_logging.py` — `get_logger` contract: default name/level,
  env-driven levels and validation, handler dedup, stderr emission, no propagation.
- `python/empiroar/tests/test_config_bindings.py` — `threads` getter/argv/pickle
  round-trip on the generated configs; guards the explicit `threads` interface this
  contract must not change.
- `crates/pyo3-empiroar/src/config_alignment_tests.rs` and `cargo test -p xtask` —
  generated-boundary alignment guards; no generated file is edited by hand.
- `python/empiroar-testkit/tests/test_settings.py` — the **separate** testkit resolver
  (pydantic-settings, provenance, discovery); stays separate by design.

## Codegen baseline

`cargo xtask codegen --check` must stay clean: `--settings` and
`--show-effective-settings` live in `crates/empiroar/src/cli/args.rs`, and the
generated source hash is refreshed through `cargo xtask codegen` (never by
hand). No generated file is edited by hand.

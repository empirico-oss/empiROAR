# empiroar xtask

This crate contains repository maintenance commands that are run with Cargo's
[`xtask`](https://github.com/matklad/cargo-xtask) pattern. It is not published or
used by the empiroar runtime.

Currently, the xtask generates the Python configuration bindings (e.g. `GwasConfig` / `WgrConfig` etc.) and CLI argv
renderers from the clap argument definitions in
`crates/empiroar/src/cli/args.rs`. This keeps the Rust CLI, PyO3 configuration
classes, Python type stubs, and testkit CLI invocation behavior aligned.

## Usage

Run the generator after changing CLI arguments, clap defaults, generated Python
configurations, or renderer metadata:

```console
cargo xtask codegen
```

Check that committed generated files are current without modifying them:

```console
cargo xtask codegen --check
```

The check command is also run in CI.

## Generated files

The command updates:

- `crates/pyo3-empiroar/src/config_generated.rs`
- `crates/empiroar/src/cli/argv_generated.rs`
- `crates/empiroar/src/cli/occurrences_generated.rs`
- `python/empiroar/empiroar/core/_empiroar.pyi`
- the section of `docs/user-guide/configuration.md` between
  `<!-- @generated write-mode-matrix begin -->` and
  `<!-- @generated write-mode-matrix end -->`
- `python/empiroar/tests/fixtures/write_mode_matrix.json`

The last two render `WRITE_MODE_MATRIX` (`xtask/src/write_mode_matrix.rs`): one
row per command and argument case that takes `--write-mode`, with the modes its
domain admits, the unit, where `error-if-exists` refuses existing output, and
whether skip avoids compute. Every run checks the rows against the clap model:
a command whose args struct declares `write_mode` (directly or through
`#[command(flatten)]`) without a row, or a row for a command without one, fails
the run. `python/empiroar/tests/test_write_mode_contract.py` runs the fixture
against the CLI, so a row that disagrees with its domain's
`WriteModeSupport` literal fails that test.

Occurrence capture adds three `#[arg(skip)]` fields to every analysis args
struct (`occurrences`, `threads_explicit`, `from_python`). Generated
`into_args` literals name them. The stub's `__reduce_ex__` protocol parameter
is `SupportsIndex`, matching `object.__reduce_ex__`.

Do not edit these files directly. Change the clap definitions or the generator,
run `cargo xtask codegen`, and commit the resulting generated output.

Repeatable flags whose clap `value_name` contains `=` need a
`Kind::Map` entry in `xtask/src/render_model.rs`. Codegen rejects an unmapped
flag rather than projecting it as a Python list. Choose the map value type to
match the argument's parser; a flag that needs multiple values per key needs
an explicit API design.

The `.pyi` is mostly rendered from the clap definitions, with two exceptions
that are still generator-owned rather than hand-maintained:

- the shared config-class methods (`GENERATED_STUB_METHODS`), appended to both
  generated and hand-written config classes;
- the typed process-settings stubs (`GENERATED_SETTINGS_STUBS`), emitted as a
  delimited `# @generated settings-stubs begin/end` section at the end of the
  file. These are not clap-derived — the settings view lives in the
  hand-written PyO3 module `pyo3-empiroar/src/settings.rs` — so their stub text
  lives in `xtask/src/main.rs` and is re-emitted idempotently; a deleted,
  truncated, or hand-edited section is repaired by regeneration, and
  `cargo xtask codegen --check` flags it as stale like any other drift.

## Reader inputs

Each `ToolDescriptor` row carries an `inputs` column beside `results`, mapping
`(config, field)` to the reader kinds that field accepts in place of its path
string. It is the single source of truth for result chaining and drives two
generated surfaces:

- the stub union: an annotated field's `__init__` parameter is typed
  `str | RoarDataset` (optional fields add `| None`, e.g. gwas
  `loco_root: str | WgrResults | None`), while the stored attribute stays
  `str`;
- the runtime kind check: the generated constructor resolves a non-string
  argument by calling its `__empiroar_input__()` and raising `TypeError`
  unless the returned `kind` is in the field's accepted set. The generated
  constructors pass config name, field name, and accepted kinds as literals
  to the shared helper `pyo3-empiroar/src/input_ref.rs`, which itself never
  names a reader class, and the clap definitions in `args.rs` never name one
  either — reader names live in this table, the stub it renders, and the
  Python readers.

Every generated config also gains a non-CLI `input_provenance` field: a
read-only mapping of annotated field name to the `InputRef` record
(`kind`, `path`, `tool`, `run_id`, `workflow_run_id`) the caller's reader
reported. It appears in the text signature, `to_dict()`, and pickling, is a
constructor keyword (validated: the recorded path must match the resolved
field value), and never reaches `into_args`, argv, or occurrence tracking.

`validate_reader_inputs` runs on every `cargo xtask codegen` before generation
and bails — naming config, field, and reader — when a row:

- names a field the tool's args struct does not project;
- annotates a field whose kind is not `Kind::Direct` or whose type is not
  `String` / `Option < String >` (list-valued, CSV, and map fields are
  rejected so extending to one is a deliberate design change, not a quiet
  table edit);
- annotates `output`;
- names a reader outside `INPUT_READERS`, the closed set of readers that
  implement `__empiroar_input__` in
  `python/empiroar/empiroar/results/results.py` (currently `GwasResults`,
  `RoarDataset`, `WgrResults`);
- names a reader that no tool row carries in its `results` column (the stub
  imports reader types from there only);
- has an empty or duplicated reader list, or duplicates a field within a
  row.

### Adding a field or reader

To let another config field accept a reader:

1. Add a `ReaderInput { field, readers }` entry to that tool's `inputs`
   column (or a new `..._INPUT` const when a new reader set appears).
2. Run `cargo xtask codegen`; validation fails loudly if the field or
   reader is wrong, and the stub/constructor regeneration follows.

To accept a new reader kind:

1. Implement `__empiroar_input__` on the reader class in
   `python/empiroar/empiroar/results/results.py` — a fixed `kind` literal, the
   reader's `output_path`, and the run identity `open_results` binds — and
   add the class to that module's `_INPUT_READERS` tuple so identity binding
   reaches it.
2. Extend `INPUT_READERS` in `xtask/src/main.rs`.
3. Name the reader in the relevant row's `inputs`; its tool row must also
   carry it as its `results` reader, or validation rejects it.

The contract's other side is pinned by a Python test,
`test_tool_readers.py::test_every_stub_reader_input_kind_implements_the_input_protocol`:
every reader kind the stub unions name implements the protocol and is
accepted by the generated constructors at runtime.

## Development

Run the xtask tests with:

```console
cargo test -p xtask
```

Generator changes should preserve deterministic output and keep
`cargo xtask codegen --check` passing after generation.

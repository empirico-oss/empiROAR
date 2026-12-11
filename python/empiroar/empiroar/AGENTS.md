## Layout
This directory is the PEP 420 implicit-namespace root for the `empiroar`
distribution (no `__init__.py` here). Four regular packages live under it, each
carrying its own `py.typed` and each declared in `WHEEL_OWNERSHIP`
(`python/empiroar-dev/empiroar/dev/verify_wheel_layout.py`) — a new one that is not
declared there fails the wheel gate:
- `core/` — the native extension (`_empiroar.abi3.so` + `_empiroar.pyi`,
  including the LD/MR metadata payload records), config classes, run
  entrypoints, logging, settings, and the CLI shim.
  Public API re-exported from `empiroar.core`.
  `core/ext/` holds everything library-specific about the dataframe
  conversions: `pandas.py`, `polars.py` and `pyspark.py` (the conversion
  functions; `pyspark.py` also has the public `REQUIRED_SPARK_CONFS` and
  `get_spark_session`) and `optional.py` (`require_optional_dependency`, the
  single place a missing library becomes an `ImportError` naming the extra).
  These modules import their library only inside the functions that need it, so
  nothing under `core/` or `results/` imports pandas, Polars or PySpark at module
  load, and each function checks the dependency before it reads data. Because
  `core` must not import `results`, they take reader callables and small
  structural `Protocol`s for what they consume.
  `results/_dataframes.py` holds the two mixins that expose them as methods:
  `ArrowDataFrameConversions` (`to_pandas`, `to_polars`; needs the Arrow hook,
  which every source has) and `FilesystemDataFrameConversions` (`to_pyspark`;
  needs the filesystem handoff, which only `ResultsAccessor` has).
- `results/` — the read side: accessors, engines, records, translators, filters,
  and the result/roar-dataset classes. Public API re-exported from
  `empiroar.results`. Depends on `core` at runtime (handle types, logs, settings);
  `core` does not depend on `results` (`_empiroar.pyi` may type-import `results`
  under `TYPE_CHECKING` only).
- `experimental/` — the opt-in path for prototype analyses, mirroring Rust's
  `empiroar::experimental`. Re-export only; the implementations stay in `core` and
  `results`. See "Experimental surfaces" below.
- `utils/` — cross-cutting helpers (credentials provider).

## Experimental surfaces
A prototype behind the `empiroar-experimental` boundary is gated in Rust by a cargo
feature, and cargo features do not survive packaging — so `pyo3-empiroar` ships
`experimental` in its `default` set and every Python caller has the prototypes
whether they asked or not. `core/experimental.py` is the substitute: an
`EMPIROAR_EXPERIMENTAL` policy (`warn` default / `allow` / `deny`) applied by
`require_experimental(surface)`.

When adding a Python surface for a prototype:
- Decorate it with `@experimental` (`core/experimental.py`). One act marks it for
  `is_experimental` and applies the gate, so the two cannot drift. On a class the
  decorator wraps `__init__`, which is what makes every classmethod factory
  inherit the gate; type-checker signatures survive because the decorator is typed
  `(_T) -> _T`.
- Use `@experimental(emit_runtime_warning=False)` for a payload type built inside an
  already-gated call (`PairwiseMrCounts`, the metadata record class):
  discoverable, but it does not warn a second time for one call.
- Never gate a module import. Under `deny` that makes the surface unimportable, so
  the policy becomes undiscoverable from it, and the flat re-export path stays
  ungated anyway. Gate the narrowest funnel every caller passes through.
- A Rust-defined class has no Python definition site; mark it where the name is
  published (see `MrConfig` in `core/__init__.py`) so `is_experimental` does not
  depend on import order.
- Re-export it from `experimental/<analysis>.py` as the same objects, not copies.
- Say in the docstring that schemas, ids, and the API itself may change with no
  deprecation cycle.

Every warning category empiroar invents belongs in `core/warnings.py` and must derive
from `EmpiroarWarning`, so `filterwarnings(category=EmpiroarWarning)` stays a complete
instruction. Errors mirror this: derive from the Rust-defined `EmpiroarError` (a
`RuntimeError`, so deriving breaks no existing `except`), which is why
`ExperimentalDeniedError` does. Each signal type lives with the concept that raises it
— `ExperimentalWarning` and `ExperimentalDeniedError` both in `core/experimental.py` —
while only the cross-cutting bases live in their own module. `EmpiroarWarning` subclasses `Warning` directly rather than `UserWarning`,
so a blanket `simplefilter("ignore", UserWarning)` cannot sweep it up. The
`DeprecationWarning` from the generated config-alias shims is deliberately outside this
tree: deprecation semantics are standard and already filtered by callers.

`require_experimental` remains public for a surface the decorator cannot reach, but
prefer the decorator: a hand-placed call gates without marking, leaving the surface
invisible to `is_experimental` and to the test that asserts the experimental set.

## Design Goals
- Enable a fully-typed API if possible
- Provide user-friendly API with complexities around low-level filesystem access abstracted from the user
- Provide simple building blocks which solve lower-level concerns around accessing / retrieving data efficiently (enabling things like predicate pushdown) that users can build more complex analytics capabilities on top of
- Make it easy to extend to other dataframe / analytics libraries, including those with built-in distributed processing capabilities
- Make dependencies for non-core functionality and extensions (pandas / polars / daft etc.) optional
- Limit the amount of lower-level classes a user has to interact with. Most users will primarily be looking to just get a dataframe of results or metadata, and should primarily only need to interact with the adapter for the dataframe type they want to use (e.g. PandasResultsAdapter)
- behavior should be predictable; objects that can be constructed in similar ways should be

## Instructions
- Use generics if necessary to ensure API is fully type-hinted, even for protocol variants
- Use protocols to define API expectations where needed

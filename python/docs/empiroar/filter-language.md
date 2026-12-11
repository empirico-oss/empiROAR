# Filter language

This document specifies the `Filter` type, its public helpers, how engines compile it, and how the contract evolves over time. It is the deep-dive companion to `architecture.md`.

## Goals

1. Users build filters from named, composable helpers — never by importing PyArrow types or constructing expressions by hand.
2. Filters are values: opaque to callers, `__eq__`/`__hash__`-friendly, freely passed around and serialized for logging.
3. The `Filter` type is engine-agnostic at the public boundary even when the initial implementation is Arrow-specific.
4. Compilation to a concrete engine expression happens **only** at the engine boundary, never inside accessors or user code.
5. Predicate pushdown is encouraged for partition-keyed predicates; row-level predicates are best-effort and clearly documented as such.

## Public surface

### The `Filter` type

```python
class Filter:
    """Opaque filter value. Construct via the helpers in this module."""

    def __and__(self, other: Filter) -> Filter: ...
    def __or__(self, other: Filter) -> Filter: ...
    def __invert__(self) -> Filter: ...

    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

    def __repr__(self) -> str: ...
```

Users **never** construct `Filter` directly. The helpers do that.

### Helpers

```python
def phenotypes(*phenotype_id: str) -> Filter: ...
def chroms(*chrom: str) -> Filter: ...
def sample_sets(*sample_set_id: str) -> Filter: ...
def sample_set(sample_set_id: str) -> Filter: ...    # convenience for the single-id case

def and_(*filters: Filter) -> Filter: ...
def or_(*filters: Filter) -> Filter: ...
def not_(filter: Filter) -> Filter: ...
```

Each `phenotypes(*ids)` / `chroms(*ids)` / `sample_sets(*ids)` rejects empty input with a `ValueError`. `and_`/`or_`/`not_` are the structural combinators; users should prefer these over Python `&` / `|` / `~` for readability, but the operator forms work.

### Helpers (deferred)

- `run_ids(*ids)` — current parquet output has no `run_id` provenance (not a partition key, not a column), so this helper cannot be implemented at present. Reconsider only if `run_id` is added to the on-disk layout.
- Row-level helpers (`p_value_below(threshold)`, `maf_above(...)`, etc.) — added on demand, one helper per supported predicate. We do not add a generic `field(name) > value` helper because it leaks the underlying expression API.

## Initial implementation: opaque wrapper

In the initial implementation, `Filter` is a thin wrapper around `pyarrow.dataset.Expression`. Helpers return `Filter` instances; the engine boundary unwraps them.

```python
# filters.py — initial implementation sketch
@dataclass(frozen=True, slots=True)
class Filter:
    _expression: pyarrow.dataset.Expression

    def __and__(self, other: Filter) -> Filter:
        return Filter(self._expression & other._expression)

    def __or__(self, other: Filter) -> Filter:
        return Filter(self._expression | other._expression)

    def __invert__(self) -> Filter:
        return Filter(~self._expression)


def phenotypes(*phenotype_id: str) -> Filter:
    if not phenotype_id:
        raise ValueError("phenotypes() requires at least one phenotype_id")
    return Filter(pyarrow.dataset.field("phenotype_id").isin(phenotype_id))
```

**Engine boundary:**

```python
# engines/arrow.py — initial implementation
class ArrowParquetResultsEngine:
    def count_rows(self, filter: Filter | None) -> int:
        expr = _compile(filter)
        return self._dataset().count_rows(filter=expr)


def _compile(filter: Filter | None) -> pyarrow.dataset.Expression | None:
    if filter is None:
        return None
    return filter._expression
```

The leading underscore on `_expression` makes it clear this is not part of the user-facing API. `Filter` does not expose any other accessor; even `repr` is implemented in terms of the expression's string repr, not by exposing the expression itself.

**Equality and hashing:** delegated to the wrapped expression's repr (`pyarrow.dataset.Expression` is not directly hashable). This is good enough for caching purposes; it should not be used for semantic equivalence.

## North-star: engine-agnostic AST

When the second engine arrives (Daft, PySpark, Ray, or a Rust-backed engine), `Filter` will be re-implemented as a small algebra. The user-facing helpers in this document **do not change** when that happens; only `filters.py` and the engine compilers change.

Sketch of the future shape:

```python
# logical column names; not bound to any engine
class _Node: ...

@dataclass(frozen=True, slots=True)
class _Eq(_Node):
    column: str
    value: object

@dataclass(frozen=True, slots=True)
class _In(_Node):
    column: str
    values: tuple[object, ...]

@dataclass(frozen=True, slots=True)
class _And(_Node):
    children: tuple[_Node, ...]

@dataclass(frozen=True, slots=True)
class _Or(_Node):
    children: tuple[_Node, ...]

@dataclass(frozen=True, slots=True)
class _Not(_Node):
    child: _Node


@dataclass(frozen=True, slots=True)
class Filter:
    _ast: _Node
    # __and__/__or__/__invert__ build new ASTs


# Each engine has a compiler:
class ArrowFilterCompiler:
    def compile(self, filter: Filter) -> pyarrow.dataset.Expression: ...

class DaftFilterCompiler:
    def compile(self, filter: Filter) -> daft.Expression: ...
```

### Filter representation change (deliberate)

The migration from "`Filter` wraps an Expression" to "`Filter` is an AST" **changes** how engines extract the underlying predicate, but does **not** change:
- `Filter`'s public surface (`__and__`, `__or__`, `__invert__`, `__eq__`, `__hash__`, `__repr__`),
- the names or signatures of any helper function,
- the type users see in API signatures.

The contract change is therefore **internal**. The architecture intentionally keeps engines as the only callers of `_expression` (or, later, the AST visitor) so the migration is contained.

A migration test should be added when the AST lands: same set of helper invocations, same observable behavior on the Arrow engine, before and after.

## Compilation rules

### Pushdown semantics

Engines compile a `Filter` to a backend expression and pass it to whatever pushdown machinery the backend supports. For the Arrow engine:

- **Partition columns** (`phenotype_id`, `chrom`, `sample_set_id`): pushed into `pyarrow.dataset` partition pruning. Reads only matching directories.
- **Row-level columns**: passed as a row-level filter. `pyarrow.dataset` reads the relevant Parquet row groups and applies the filter; full files are still opened, but rows that do not match are skipped before they reach Arrow tables.
- **Mixed**: partition predicates prune the file list first, then row-level predicates apply within the surviving files.

Engines do not optimize the AST themselves (no constant folding, no DNF normalization). The Arrow boundary trusts `pyarrow.dataset` to do whatever optimization it does. When the AST lands, engine compilers may add backend-specific normalization, but the public type does not.

### Errors

- Empty helper input → `ValueError` at the helper site (caller stack), not at the engine.
- Filter references a column not present in the schema → engine raises `EmpiroarFilterColumnNotFoundError(column, available_columns)` at compile time. The initial implementation may inherit `pyarrow`'s less-friendly error; the wrapper exception is a clean-up to add.
- Filter on a row-level column with a partition-only-capable backend (future Daft/Spark scenario) → engine compiles it but warns once that the predicate cannot be pushed down.

## Sort interaction

`Sort` is its own value type (see `architecture.md`). Filters and sorts compose at the engine boundary: `engine.to_arrow_table(filter=f, sort=s, limit=n)` where `n = take(n)` from the accessor. Engines apply the filter first, then the sort, then the limit. The Arrow engine sorts the materialized table; future distributed engines may push sort + limit into the backend.

## Filter equality and serialization

- `Filter.__eq__` returns `True` iff the underlying representation is equal. In the initial implementation that means the wrapped expression's `repr()` matches; in the AST world it means structural AST equality.
- `Filter` is `__hash__`-able, primarily to support memoization in tests and future caching engines.
- `repr(filter)` returns a stable, human-readable string (e.g. `Filter(phenotype_id IN ('phen1', 'phen2'))`) suitable for log messages.
- Pickle support is **not** a goal for the initial implementation. An AST-based implementation can add it cleanly because all nodes are frozen dataclasses.

## Testing strategy

- Unit tests for each helper: empty input raises, single-id and multi-id construction round-trip through `count_rows` against a fixture dataset.
- Combinator tests: `and_(phenotypes(...), chroms(...))` excludes correct rows; De Morgan-style identities (`not_(or_(a, b)) == and_(not_(a), not_(b))` semantically) hold against the engine.
- Engine compilation tests: each `Filter` compiles to a well-formed `pyarrow.dataset.Expression` (iter 1) without exception, and produces the expected counts on a tiny on-disk fixture.
- Future migration: a single test file is duplicated against the AST implementation when the second engine lands, verifying behavioral equivalence.

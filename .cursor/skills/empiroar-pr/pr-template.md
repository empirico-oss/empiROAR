# PR body template (empiroar)

Copy and fill for **empiroar** pull requests. Keep `Closes #NNN` on line 1 when appropriate. Before, After, and Behavior stay on every PR. Delete Benchmarks when the change has no measurement.

````markdown
Closes #NNN

## TLDR

One paragraph: what was wrong, what changed, default/behavior impact, link to issue TLDR if present.

## Problem

What existed before and why it was inefficient, incorrect, or hard to maintain. Be specific (duplicate code paths, format mismatch, missing config surface).

### Before

Mermaid when a module boundary, a read or write path, or a public entry point moves. Otherwise a fenced snippet copied from the diff: the old call, flag, or output.

```mermaid
flowchart TB
  A[Old path 1] --> X[Shared pain point]
  B[Old path 2] --> X
```

## Solution

What was built: key types, unified entry points, flags/APIs, preserved invariants.

### After

The same form as Before. Describes this PR's diff against its base, not the rest of a stack.

```mermaid
flowchart TB
  CLI[CLI / Python config] --> VO[Single value object or builder]
  VO --> WP[One write/read path]
  WP --> OUT[Output]
```

## Behavior

One worked example. Invocation, input, old result, new result. The result lines come from a test or a command that ran; name it. A behavior-neutral change says so and names the test that locks the old result.

```text
command: empiroar <subcommand> --flag ...
input:   <fixture or argument>
before:  <observed old result>
after:   <observed new result>
source:  <test name or command>
```

## Benchmarks (optional)

**Fixture:** dataset, sample/variant counts, command flags.

| Regime | Variant A | Variant B | Delta |
|--------|-----------|-----------|-------|
| Local  | ...       | ...       | ...   |
| GCS    | ...       | ...       | ...   |

**Interpretation:** why results differ by environment (page cache vs object-store IO, etc.).

## Test plan

- [ ] Rust unit tests: ...
- [ ] Rust integration: ...
- [ ] CLI parsing: ...
- [ ] Python bindings + footer/schema checks: ...
- [ ] Docs: ...
- [ ] Benchmarks (if applicable): ...
````

## Title guidance

- Imperative, scoped: `Add configurable genotype column Parquet compression (ZSTD default)`
- Not: `Fix stuff` / `WIP` / branch name alone

## Issue linking keywords

| Keyword | Effect on merge |
|---------|-----------------|
| `Closes #NNN` | Closes issue |
| `Fixes #NNN` | Closes issue |
| `Refs #NNN` | Links only, does not close |

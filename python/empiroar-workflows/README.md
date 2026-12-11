# empiroar-workflows

`empiroar-workflows` runs Empiroar tool commands locally or with Google Cloud
Batch through one session-scoped surface. `get_session_context()` returns a
`SessionContext` whose `tools` registry holds one handle per generated tool —
`ctx.tools.gwas`, `ctx.tools.convert`, … — and each handle creates immutable
`ToolRunSpec` values with the real generated config constructor and executes
them: `run` blocks until every step is terminal, `submit` coordinates on a
background thread. One call accepts a raw config, a spec, a
`GwasBatching(...).split(config)` steps collection, or a mixed list of configs
and specs; every config becomes one independently scheduled step writing one
shared output.

## Table of contents

- [Installation](#installation)
- [Run a command locally](#run-a-command-locally)
- [Invoker defaults and precedence](#invoker-defaults-and-precedence)
- [Run a list of configs](#run-a-list-of-configs)
- [Run in batches](#run-in-batches)
- [Synchronous and asynchronous execution](#synchronous-and-asynchronous-execution)
- [Cancel a run](#cancel-a-run)
- [Reopen and list runs](#reopen-and-list-runs)
- [Save and load run specs](#save-and-load-run-specs)
- [Run with Google Cloud Batch](#run-with-google-cloud-batch)
- [State and workspaces](#state-and-workspaces)
- [Read results](#read-results)
- [Additional references](#additional-references)

## Installation

Install the Python package and confirm that the `empiroar` command is
available:

```console
pip install empiroar-workflows
empiroar --version
```

Python 3.11 or later is required. The `empiroar` binary is needed only when a
run actually executes locally: sessions, handles, specs, and planning never
resolve the binary, so the missing-binary error surfaces only from a local
execution (see [Invoker defaults and precedence](#invoker-defaults-and-precedence)).

## Run a command locally

Create a session once, compose the run specification through the tool handle,
and execute it. The default session persists every run's state as JSON under
the default state root, and the default invoker runs one local `empiroar`
command per step and waits for it to finish.

```python
from empiroar.core import GwasConfig
from empiroar.workflows import get_session_context

ctx = get_session_context()

config = GwasConfig(
    genetic_data="/data/study/genotypes.roar",
    phenotype_data="/data/study/phenotypes.parquet",
    output="/data/results/gwas",
    sample_set={"all": "/data/study/all.samples"},
    phenotypes=["height"],
    target_chromosomes=["chr1"],
    write_mode="error-if-exists",
)

# The handle's call accepts exactly the arguments GwasConfig(...)
# accepts and returns one frozen run specification:
spec = ctx.tools.gwas(
    genetic_data="/data/study/genotypes.roar",
    phenotype_data="/data/study/phenotypes.parquet",
    output="/data/results/gwas",
    sample_set={"all": "/data/study/all.samples"},
    phenotypes=["height"],
    target_chromosomes=["chr1"],
    write_mode="error-if-exists",
)

run = spec.run(print_progress=True)
print(run.status.value)
```

A handle also executes raw generated configs directly —
`ctx.tools.gwas.run(config)` — with exactly the same blocking semantics. WGR,
Convert, and every other generated tool use the same session and the same
pattern: the tool identity, output path, CLI tokens, and results reader all
travel with the config itself through `Config.tool()`.

Read the run's typed results with `run.get_results()`; see
[Retrieving results](../../docs/user-guide/python-api/empiroar-workflows/usage.md#retrieving-results).

## Invoker defaults and precedence

Each handle execution resolves exactly one invoker, in this order:

1. the explicit `invoker=` argument of `run`/`submit`;
2. the invoker the input specs captured at creation — a `with_invoker(...)`
   value, or the tool/session default that was current when the spec was
   created;
3. the tool default — `ctx.tools.gwas.set_default_invoker(invoker)`;
4. the session default — `ctx.set_default_invoker(invoker)`;
5. a local subprocess invoker, constructed lazily at execution time.

Passing `None` to either setter clears that level. The lazy local fallback is
the bottom level: a session is fully usable on a machine without the
`empiroar` binary — creating sessions and handles, composing specs, and
planning all work — and the missing-binary error appears only when an
execution actually falls back to local execution.

A spec captures the resolved tool/session default and the session's state
backend once, at creation; `with_invoker(invoker)` returns a frozen copy bound to
one invoker. Direct `spec.run()` / `spec.submit()` uses the captured invoker, and
when that is `None` it uses the lazy local fallback even if defaults were set
later. `handle.run(spec)` / `handle.submit(spec)` reads its defaults at call
time: a spec whose captured invoker is `None` contributes no invoker, and the
handle's current tool default, current session default, or local fallback
applies in that order. Raw configs behave the same way.

In a list of specs with no explicit `invoker=`, all non-`None` captured
invokers must be the same object. An explicit `invoker=` overrides them all and
skips the conflict check.

## Run a list of configs

Pass a homogeneous sequence of configs of one generated type to the tool
handle; raw configs and specs of the same tool mix freely in one call. Each
config becomes its own step under a positional index key `{tool}-{index:05d}`
(`gwas-00000`, `gwas-00001`, …); repeated or equal config values are legal, so
the key encodes position, never config content. Every step must write the
same output path.

```python
chroms = ["chr1", "chr2", "chr3"]
run = ctx.tools.convert.run(
    [ConvertConfig(output="/data/study/genotypes.roar", bed=f"/data/plink/{c}.bed",
                   bim=f"/data/plink/{c}.bim", fam="/data/plink/samples.fam")
     for c in chroms],
    max_concurrency=5,
)

for step in run.steps:
    print(step.step_key, step.status.value)   # convert-00000, convert-00001, ...
```

Mixed config types, empty input, differing output paths, a spec for another
tool, and a spec whose snapshotted state backend differs from the session's
are rejected synchronously during preflight — before any run state is created
or anything is submitted.

## Run in batches

GWAS is the one batchable tool: calling its handle returns a spec
carrying the real `GwasBatching` model, and `.batched(...)` attaches the
validated options to a new frozen spec. Chain it, inspect the plan, and
execute — no separate split call and no executor-specific batching keyword:

```python
spec = ctx.tools.gwas(
    genetic_data="/data/study/genotypes.roar",
    phenotype_data="/data/study/phenotypes.parquet",
    output="/data/results/gwas-batched",
    sample_set={"AFR": "/data/study/afr.samples",
                "EUR": "/data/study/eur.samples"},
    phenotypes=["height", "bmi"],
    target_chromosomes=["chr1", "chr2"],
    write_mode="error-if-exists",
).batched(
    sample_sets_per_batch=1,
    phenotypes_per_batch=1,
    chroms_per_batch=1,
)

run = spec.run(max_concurrency=4, print_progress=True)

for step in run.steps:
    print(step.step_key, step.status.value)
```

Batching keeps the caller's `write_mode`, and all three modes work for
shared-root batches: `error-if-exists` (the default) guards against accidental
overlap, `append-skip-existing` resumes a partially completed run, and
`overwrite` recomputes.

`.batched(...)` accepts exactly the arguments `GwasBatching(...)` accepts
(field names validate through the real model) and returns a new frozen
spec: the original is unchanged, and a second `.batched(...)` call
replaces the whole options value — omitted fields fall back to the
model's defaults, never to the earlier call's values. The split itself is
never duplicated: `planned_steps()` and `run`/`submit` produce exactly
what `GwasBatching(...).split(config)` produces, including the
human-readable step keys and the run's
`{"strategy": "gwas", "options": ...}` provenance.

A batched spec executes only by itself — pairing it with any other config
or spec in one call is rejected before any run state is created. Other
tools have no batching: pass a raw list of configs instead.

The direct split facade remains a first-class input for callers that
build the plan separately. Splitting the fluent spec's config with the
same options plans the same run:

```python
from empiroar.workflows.tools.gwas.gwas import GwasBatching

steps = GwasBatching(
    sample_sets_per_batch=1,
    phenotypes_per_batch=1,
    chroms_per_batch=1,
).split(spec.config)
run = ctx.tools.gwas.run(steps, max_concurrency=4)
```

Running one unchanged GWAS step needs no batching at all — pass the
config itself, or a spec that never calls `.batched(...)`.

## Synchronous and asynchronous execution

Use `run` when Python should wait for the entire run. `spec.run()` — or
`ctx.tools.gwas.run(config)` — executes in the caller thread and returns only
after every step is terminal:

```python
run = spec.run()
print(run.status.value)
```

Use `submit` to coordinate in a background thread:

```python
run = spec.submit()
print(run.get_status())

run.poll_for_completion(timeout=3600, poll_interval=5)
print(run.status.value)
```

`submit` performs planning, validation, and run-state initialization
synchronously in the caller, then moves coordination onto one dedicated
non-daemon thread and returns immediately. Background execution remains part
of the current Python process. It is not a detached or resumable service.

## Cancel a run

`run.cancel(force=False)` requests cooperative cancellation of any run
coordinated through a state backend — one returned by `run`, `submit`,
`ctx.get_run(...)`, `ctx.get_runs()`, or `RunGroup.refresh()`. The request
is durable evidence of *intent*, never terminal proof: `cancel` records the
request on the run's state backend, wakes a live coordinator for the run in
this process, and returns without waiting for terminal status. Always poll
afterwards and inspect status — a completion race may legitimately record an
active step's real terminal evidence instead of a cancellation:

```python
run = spec.submit(max_concurrency=4)

run.cancel()                        # request, then observe the outcome:
run.poll_for_completion()
print(run.status.value)             # "cancelled" only once terminal
```

Cancelling a run that is already terminal is a no-op: nothing is recorded
and status is unchanged. `force=True` escalates the request (an exact
boolean); what force means depends on the backend — locally it skips the
graceful shutdown period, while Google Cloud Batch exposes no kill operation
stronger than a cancellation request, so force only reissues an accepted
request and never promises a forced remote kill.

When no coordinator for the run is registered in this process, the request
is still persisted and a `RuntimeWarning` is emitted: a live coordinator in
another process honors it on its next control poll, but v1 cannot
distinguish that case from a coordinator that has died. The warning does not
mean the request failed to persist — a remote job orphaned by a dead
coordinator still needs operator cleanup (using the persisted `backend_id`
for Batch steps). A dry-run preview has no cancellation capability and
raises if cancelled.

Every run view keeps read-only `status`/`steps`/plan projections;
`cancel()` is the one narrow request method and never mutates recorded
evidence. See the usage guide's
[Cancel a run](../../docs/user-guide/python-api/empiroar-workflows/usage.md#cancel-a-run) section for
the local, external-live, and dead-coordinator cases.

## Reopen and list runs

Inspect an existing run through the session, typed by the tool it was planned
with:

```python
observed = ctx.get_run(run.run_id, tool=ctx.tools.gwas)
print(observed.get_status())
```

Without a selector, the tool identity arrives from the persisted run state
and the view is untyped. A reader-less tool still returns `None` from
`get_results()`, and a run whose recorded tool name no generated tool has
stays fully inspectable — only `get_results()` raises for it:

```python
observed = ctx.get_run(run.run_id)
print(observed.tool_name, observed.get_status())
```

List every run published on the session's state backend:

```python
from empiroar.workflows.model import ToolRunStatus

group = ctx.get_runs()                          # RunGroup[Any]
for run in group:
    print(run.run_id, run.tool_name, run.status.value)

any_gwas = ctx.get_runs(tool="gwas")            # string selector: untyped
gwas_runs = ctx.get_runs(tool=ctx.tools.gwas)   # handle selector: RunGroup[GwasResults]

succeeded = gwas_runs.filter(status=ToolRunStatus.SUCCEEDED)
one = succeeded.get(run_id)                     # KeyError if this snapshot lacks it
current = succeeded.refresh()                    # same run IDs, reloaded state
```

A group is one eager immutable snapshot in the backend's own discovery order —
v1 deliberately promises no sorting. `filter` and `for_tool` select from the
cached snapshots and return new groups; `get(run_id)` returns the unique
member recording that identity or raises `KeyError`. `refresh()` reloads
exactly the group's own run IDs — it observes state written since the
snapshot was taken but never discovers runs published after it; call
`ctx.get_runs()` again for a fresh discovery snapshot.

Listing distinguishes partial from corrupt state. An empty or partially
initialized reservation was never a published run and is silently absent —
no warning. A run whose publication marker exists but whose state cannot be
opened coherently is skipped with one `RuntimeWarning` naming the run, so one
corrupt run never breaks the listing; it still fails loudly when addressed
directly through `get_run`.

Every lookup and listing result observes persisted state only — none
resumes execution — and each view's run/step projections stay read-only
apart from the narrow `cancel()` request method. The persisted run state
uses schema version 2.

## Save and load run specs

A spec is a frozen value, so it stores and reloads as a strict, versioned
JSON document — portable, inspectable, and safe to decode because
decoding never executes code:

```python
import json

document = spec.to_dict()                    # plain JSON-compatible dict
with open("/data/plans/run-spec.json", "w") as handle:
    json.dump(document, handle)

# Later — possibly in another process or on another machine:
from empiroar.workflows.specs import ToolRunSpec

with open("/data/plans/run-spec.json") as handle:
    spec = ToolRunSpec.from_dict(json.load(handle))

run = spec.run(invoker=invoker)              # executes like any spec
```

Decoding is strict: the document's key sets, integer schema version, tool
identity, invoker, batching, and state backend are checked exactly, and
every reference resolves through closed registries — nothing recorded in
the document is imported or executed. Only the two built-in invokers and
the durable JSON state backend serialize; a spec snapshotted on an
in-memory or custom backend, or carrying a custom invoker, raises
`TypeError` naming the unsupported type. An unresolved invoker stays
`None`, so serializing and decoding need no local binary. The paths
inside a document — the normalized state root and any recorded local
executable/workspace — are machine-local values recorded verbatim: a
document replays where those locations mean the same thing, and a
recorded local executable is revalidated to still exist at decode time.
See the usage guide's
[Save and load run specs](../../docs/user-guide/python-api/empiroar-workflows/usage.md#save-and-load-run-specs)
section for the full schema, portability, and security notes.

## Run with Google Cloud Batch

Make a `GcpBatchInvoker` the session default — or pass it explicitly to any
`run`/`submit` call, or capture it on a spec with `with_invoker` — to submit
each command as a Google Cloud Batch job instead of a local subprocess.

```python
from empiroar.workflows import GcpBatchInvoker
from empiroar.workflows.tools.gwas.gwas import GwasBatching

invoker = GcpBatchInvoker(
    region="us-central1",
    machine_type="c4-highcpu-16",
    disk_type="hyperdisk-balanced",
)
batching = GwasBatching(
    sample_sets_per_batch=1,
    phenotypes_per_batch=10,
    chroms_per_batch=1,
)

ctx.set_default_invoker(invoker)
run = ctx.tools.gwas.run(batching.split(config), max_concurrency=8)
```

Use cloud-accessible paths for tool inputs and outputs. The workflow does not
upload local files or rewrite paths. The configured state root remains local;
remote log locations point to Cloud Logging or the configured GCS log prefix.
See the usage guide for authentication, image, service-account, and All of Us
configuration.

### Spot placement, restarts, labels and mounts

These `GcpBatchInvoker` options are all off by default; an invoker built
without them behaves, and serializes, exactly as before.

```python
from empiroar.workflows.invokers.gcp.batch import (
    GcpBatchInputMount,
    GcpBatchInvoker,
    GcpBatchPlacement,
    GcpBatchPreemptionRestart,
)
from empiroar.workflows.invokers.gcp.instance_selector import InstanceChoice
from empiroar.workflows.tools.gwas.sizing import GwasPhenotypeStrategy

invoker = GcpBatchInvoker(
    machine_type=GcpBatchPlacement(
        instance_selector=(
            InstanceChoice(machine_type="c4-highcpu-32"),
            InstanceChoice(machine_type="c4-highcpu-16"),
        ),
        ranker="ordered",  # try the pool in this order instead of a weighted draw
    ),
    provisioning_model="SPOT",
    fallback_to_on_demand=True,  # one on-demand try of the first machine at the end
    max_walk_passes=3,  # walk the pool up to 3 times; None repeats until you stop waiting (not with the fallback)
    preemption_restart=GcpBatchPreemptionRestart(limit=1),  # resubmit a preempted step on demand
    labels={"project": "my-study"},  # extra job labels (GCP label rules apply)
    job_name_prefix="gwas-chr1",  # readable job names
    input_mount=GcpBatchInputMount(bucket="my-bucket/data"),  # mounted at /work
)
run = ctx.tools.gwas.run(
    batching.split(config),
    invoker=invoker,
    placement_strategy=GwasPhenotypeStrategy(
        phenotypes_per_core=1, min_phenotype_batch_size=1
    ),
)
```

- `fallback_to_on_demand` and `preemption_restart` require a `SPOT` or
  `PREEMPTIBLE` `provisioning_model`. The on-demand attempt runs once, after
  the last pass. A restart only follows a failure whose Batch status events
  report a Spot preemption, so out-of-memory kills and user errors still fail.
  A restarted step must be safe to run again from the start.
- A restarted step keeps reporting the backend id the coordinator first saw
  running; ask the invoker where the step really ended up with
  `invoker.landed_placement(run.run_id, step.step_key)` (machine, submitted
  argv, strategy metadata (empty for GWAS), provisioning model, restart count, live job name).
  The record lives in that invoker instance only.
- `fallback_to_on_demand` cannot be combined with `max_walk_passes=None`: an
  unbounded walk never reaches the on-demand attempt.
- `job_name_prefix` replaces the run id in the job name
  (`empiroar-<prefix>-<step digest>-<timestamp>`), so the caller owns
  uniqueness across runs.
- After a preemption restart, `StepRun.backend_id` and `step.get_logs()` refer
  to the preempted attempt. The live job is
  `landed_placement(...).job_name`, and `stdout_location` points at the live
  job. Use those whenever `restart_count > 0`. Label-based job listings
  return both the preempted and the restarted job. A failure to submit the
  restart job is logged and the original failure is reported.
- The invoker keeps every submitted step for `landed_placement`; it is not
  evicted, so build one invoker per request rather than sharing it for the
  life of a process.
- `GwasPhenotypeStrategy` carries each step's complete `--phenotypes` on every
  candidate (including the on-demand attempt) and only rewrites `--threads` and
  the machine-type tag; it skips machines too small for the whole step.
- `GwasPhenotypeStrategy` needs a C4 machine at the front of the pool.
- The machine-type tag (`gc_batch/machine_type=`) is rewritten per candidate
  wherever it appears: as its own argv token or inside a comma-joined
  `--tags` value.

## State and workspaces

The session owns one reusable state backend. Durable JSON state is the
default; pass an explicit backend to the factory for a different root:

```python
from empiroar.workflows import JsonRunStateBackend, get_session_context

ctx = get_session_context(
    state_backend=JsonRunStateBackend("/data/workflow-state"),
)
```

The factory caches one context per backend *value* for the process lifetime,
so two calls with equal durable backends return the same cached context and
share its invoker defaults. Pass `invoker=` to install the session default
at the same time (equivalent to `ctx.set_default_invoker(invoker)`; `None`
leaves the current default unchanged). For process-local in-memory state, construct the
session directly — never through the factory, whose process-lifetime cache
would keep the in-memory run state alive forever:

```python
from empiroar.workflows import InMemoryRunStateBackend, SessionContext

ctx = SessionContext(state_backend=InMemoryRunStateBackend())
```

The JSON backend owns a reusable state root and atomically reserves one
directory per run:

```text
<state_dir>/
  <run_id>/
    run.json
    steps/<encoded-step-key>.json
    .tmp/
```

Existing run directories are never deleted or reused. Failed initialization
may leave an empty or partial reserved directory because cleanup could destroy
potentially committed evidence.

Local subprocess workspaces are configured independently on the invoker:

```python
from empiroar.workflows import JsonRunStateBackend, get_session_context
from empiroar.workflows.invokers.local.subprocess import SubprocessInvoker

ctx = get_session_context(
    state_backend=JsonRunStateBackend("/data/workflow-state"),
    invoker=SubprocessInvoker(workspace_dir="/data/workflow-workspaces"),
)
```

Each step writes logs under
`<workspace_dir>/<run_id>/<encoded-step-key>/{stdout.log,stderr.log}`. The
recorded `stdout_location` and `stderr_location` are authoritative; state
layout does not imply a log location.

`dry_run=True` uses private in-memory state, creates no workspace, and does
not register the preview with the session's backend.

## Read results

After a run completes, call `get_results()` to open the output with the tool's
typed results reader:

```python
run.poll_for_completion()

if run.status.value != "succeeded":
    for step in run.steps:
        print(step.step_key, step.status.value, step.stderr_location)
    raise RuntimeError("GWAS did not complete successfully")

results = run.get_results()
```

The returned object depends on the tool, not on a caller choice:

- GWAS returns `GwasResults`; WGR returns `WgrResults`.
- Convert, VariantFilter, Sample, and Burden return `RoarDataset`.
- Tools with no reader wired into the workflow layer (PCA, projection, GRM,
  KING, and the experimental gwas-filter and hail-filter) return `None`. Open
  their output with the reader's `from_path` where one exists (for example
  `PcaResults`). LD pruning returns `LdPruneResults`.

One documented limitation: Convert **export** modes (`to != "roar"`, e.g.
`to="plink"`) execute fine, but their output is not a ROAR
dataset and the only Convert reader is `RoarDataset`, so `get_results()` cannot
read export output. It raises `ValueError` before opening a reader for both new
and persisted/reopened v2 runs, independent of completion status. Read export
artifacts directly from `run.output_path` instead.

`get_results()` opens the output that exists at that moment; it does not check
that every command succeeded. Check `run.status` or each item in `run.steps`
when complete results are required.

## Additional references

**Usage**: [Workflow examples](../../docs/user-guide/python-api/empiroar-workflows/usage.md)
**Architecture**: [../docs/empiroar-workflows/architecture.md](../docs/empiroar-workflows/architecture.md)

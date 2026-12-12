# empiroar-workflows quickstart

`empiroar-workflows` plans and runs empiROAR commands locally or as Google
Cloud Batch jobs through one session-scoped surface. `get_session_context()`
returns a `SessionContext` whose `tools` registry holds one handle per
generated tool; a handle creates frozen run specs from the real generated
config constructor and executes them — `run` blocks until every step is
terminal, `submit` coordinates on a background thread. The examples use GWAS,
but the same handle and calls work with WGR, Convert, and every other
generated tool.

## Install

Install the native bindings and workflow package. Local execution also
requires the `empiroar` executable on `PATH` — but only then: sessions,
handles, specs, and planning never resolve the binary, so the
missing-binary error surfaces only when a run actually falls back to local
execution.

```console
pip install empiroar empiroar-workflows
empiroar --version
```

The examples below are alternatives. Use a fresh output path each time you
execute a run; every non-dry run automatically receives its own run-state
directory under the session's configured state backend.

## Features

- **Concurrency management**: automatic queuing of jobs to keep costs and resource usage predictable
- **Cloud compute support**: currently supports GCP Batch (available on All-of-Us Researcher Workbench), with planned support for AWS Batch
- **Execution metadata**: automatically captures rich, inspectable metadata for every tool execution, enabling audit needs and sophisticated historical analysis

## Run GWAS locally

`get_session_context()` composes the default session with a durable JSON
state backend; the local subprocess invoker is the last-resolution default
and is constructed lazily at execution time, so each planned step runs as a
local `empiroar` subprocess once the run executes. A bare config plans
exactly one unchanged step.

```python
from empiroar.core import GwasConfig
from empiroar.workflows import get_session_context

local_config = GwasConfig(
    genetic_data="/data/study/genotypes.roar",
    phenotype_data="/data/study/phenotypes.parquet",
    output="/data/results/gwas-local",
    sample_set={"all": "/data/study/all.samples"},
    phenotypes=["height"],
    target_chromosomes=["chr1"],
    write_mode="error-if-exists",
)

ctx = get_session_context()

# Compose the frozen spec through the handle -- calling it accepts
# exactly the arguments GwasConfig(...) accepts -- then block until the
# run is terminal:
spec = ctx.tools.gwas(
    genetic_data="/data/study/genotypes.roar",
    phenotype_data="/data/study/phenotypes.parquet",
    output="/data/results/gwas-local",
    sample_set={"all": "/data/study/all.samples"},
    phenotypes=["height"],
    target_chromosomes=["chr1"],
    write_mode="error-if-exists",
)
run = spec.run()

# Or execute the raw config through the handle, the same blocking way:
run = ctx.tools.gwas.run(local_config)

print(run.status.value)
print(run.steps[0].status.value)
```

A raw list of configs works the same way: each config becomes its own step
under an index key (`gwas-00000`, `gwas-00001`, …) as long as every config is
the same generated type and writes the same output path. Raw configs and
specs of one tool mix freely in one call.

### Configuring run state and workspaces

The session owns one reusable **state backend**, configured at session
construction, never per call. Two built-in backends exist:

- **`JsonRunStateBackend(state_dir=...)`** (the default) stores one run-state
  directory per run under a local state root: `<state_dir>/<run_id>/` with
  `run.json`, `steps/`, and `.tmp/`. Every non-dry run gets a fresh run ID
  and the backend reserves the directory atomically — an existing directory
  is never deleted or overwritten, and a duplicate ID raises
  `FileExistsError`.
- **`InMemoryRunStateBackend()`** keeps run state in memory only: no state
  directory, no filesystem effect, and runs are visible only to the same
  backend instance for the current process's lifetime (there is no eviction
  and no cross-process inspection).

Three ways to hold a session over these backends:

```python
from empiroar.workflows import (
    InMemoryRunStateBackend,
    JsonRunStateBackend,
    SessionContext,
    get_session_context,
)

# Default durable JSON state under the default state root:
ctx = get_session_context()

# Durable JSON state under an explicit root. The factory caches one
# context per backend value, so two calls with equal backends return the
# same context and share its invoker defaults:
ctx = get_session_context(
    state_backend=JsonRunStateBackend("/data/workflow-state"),
)

# Process-local in-memory state (tests, throwaway runs): construct the
# session directly. The factory's process-lifetime cache would keep the
# in-memory run state alive forever, so in-memory backends are never
# passed to get_session_context.
ctx = SessionContext(state_backend=InMemoryRunStateBackend())
```

Run state persisted by this release uses schema version 3.

Local subprocess logs are independent of state. `SubprocessInvoker` owns its
own **workspace root** (`workspace_dir=...`, defaulting to
`/tmp/.empiroar/workflows/subprocess-workspaces`) and reserves
`<workspace_dir>/<run_id>/<encoded-step-key>/{stdout.log, stderr.log}` per
step; the state backend choice never changes where processes run or logs are
written. To run locally with an explicit workspace, set the invoker as a
default (or pass it to one call):

```python
from empiroar.workflows import JsonRunStateBackend, get_session_context
from empiroar.workflows.invokers.local.subprocess import SubprocessInvoker

ctx = get_session_context(
    state_backend=JsonRunStateBackend("/data/workflow-state"),
    invoker=SubprocessInvoker(workspace_dir="/tmp/gwas-workspaces"),
)
```

`invoker=` is installed with `ctx.set_default_invoker(...)` on the cached
context, so it replaces the session default for every holder of that context.
Omitting it leaves the current default untouched (a session with no default
runs the `empiroar` found on `PATH`).

There is no per-call `state_dir` argument: state is configured once on the
session, and every non-dry run gets a fresh run ID. Dry runs (`dry_run=True`)
bypass the backend and register nothing.

## Run batched GWAS on Google Cloud Batch

`ctx.tools.gwas(...)` returns a batchable GWAS spec; `.batched(...)`
attaches the validated `GwasBatching` options (sample sets, phenotypes,
chromosomes) to a new frozen spec, and running it executes exactly the
validated split. `GcpBatchInvoker` submits one Google Cloud Batch job
per planned step.

```python
from empiroar.workflows import GcpBatchInvoker, JsonRunStateBackend, get_session_context
from empiroar.workflows.invokers.gcp.batch import GoogleBatchOverrides

invoker = GcpBatchInvoker(
    region="us-central1",
    machine_type="n2-standard-8",
    overrides=GoogleBatchOverrides(
        project_id="analysis-project",
        docker_image=(
            "us-central1-docker.pkg.dev/analysis-project/empiroar/"
            "empiroar@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        ),
        service_account="empiroar-batch@analysis-project.iam.gserviceaccount.com",
    ),
)

ctx = get_session_context(
    state_backend=JsonRunStateBackend("/var/lib/empiroar/runs"),
)

# One frozen spec carrying the config, then the validated batching
# options attached fluently (.batched accepts the GwasBatching fields):
spec = ctx.tools.gwas(
    genetic_data="gs://study-data/genotypes.roar",
    phenotype_data="gs://study-data/phenotypes.parquet",
    output="gs://analysis-results/gwas/run-42",
    sample_set={
        "AFR": "gs://study-data/afr.samples",
        "EUR": "gs://study-data/eur.samples",
    },
    phenotypes=["height", "bmi"],
    target_chromosomes=["chr1", "chr2"],
    # Batches keep this mode; disjoint planned partitions share one output root.
    write_mode="error-if-exists",
).batched(
    sample_sets_per_batch=1,
    phenotypes_per_batch=1,
    chroms_per_batch=1,
)

run = spec.run(invoker=invoker, max_concurrency=4, print_progress=True)

for step in run.steps:
    print(step.step_key, step.status.value, step.backend_id)
```

This example plans eight Batch jobs: two sample sets by two phenotypes by two
chromosomes. `.batched(...)` validates immediately through the real
`GwasBatching` model and replaces any options already set on the spec; the plan
and the run are exactly what `GwasBatching(...).split(config)` would produce —
`spec.planned_steps()` shows the keyed steps before executing. A batched spec
runs only by itself, so it cannot be mixed into a list with other configs or
specs. Before running it:

- Configure Application Default Credentials for the submitting process.
- Grant the caller Batch Job Editor permissions and permission to act as the
  runtime service account.
- Use a digest-pinned image containing `empiroar` at
  `/usr/local/bin/empiroar`.
- Ensure the runtime service account can read the inputs and write the output.

The workflow does not upload data or rewrite paths. Workflow state remains in
the local state backend's root; only the GWAS inputs, outputs, and Batch
execution are remote.

## Synchronous vs. asynchronous execution

### Synchronous

`run` — on a spec or a raw-config handle call — plans, submits, and monitors
the run in the calling thread. It returns only after every step is terminal.

```python
from empiroar.workflows import JsonRunStateBackend, get_session_context

ctx = get_session_context(
    state_backend=JsonRunStateBackend("/data/workflow-state"),
)

# Runs until all steps complete before returning
run = ctx.tools.gwas.run(config, max_concurrency=4, print_progress=True)

# This will always print a terminal state
print(run.get_status())
```

Ordinary command failures are recorded on `run.steps`; they do not make `run`
raise. Inspect each step before treating the output as complete.

### Asynchronous

`submit` performs planning and validation synchronously, then coordinates the
run on a non-daemon background thread and returns immediately. 

This can be useful when running jobs in parallel using a cloud-backed invoker.

Use `get_status()` for snapshots and `poll_for_completion()` to wait.

```python
from empiroar.workflows import JsonRunStateBackend, get_session_context

gcp_invoker = GcpBatchInvoker(
    region="us-central1",
    machine_type="n2-standard-8",
    overrides=GoogleBatchOverrides(
        project_id="analysis-project",
        docker_image=(
            "us-central1-docker.pkg.dev/analysis-project/empiroar/"
            "empiroar@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        ),
        service_account="empiroar-batch@analysis-project.iam.gserviceaccount.com",
    ),
)

ctx = get_session_context(
    state_backend=JsonRunStateBackend("/data/workflow-state/gwas-async"),
)
runs = []
for config in config_list:
    runs.append(ctx.tools.gwas.submit(config, invoker=gcp_invoker, max_concurrency=4))

while True:
    print(run.get_status())
    try:
        # tail=True renders each step's live log (last 100 lines, following)
        # alongside the wait; the drain finishes before this returns.
        run.poll_for_completion(timeout=30.0, poll_interval=2.0, tail=True)
        break
    except TimeoutError:
        # A timeout ends only this wait; the workflow keeps running.
        # Viewing never cancels execution.
        pass

print("final status:", run.status.value)
for step in run.steps:
    step.print_logs(tail=200, follow=True, timeout=300)
```
```

Asynchronous execution is in-process, not detached. The Python process must
remain alive until coordination finishes. Interrupting
`poll_for_completion()` stops only that wait and does not cancel the run —
to stop a submitted run, request cooperative cancellation ([Cancel a
run](#cancel-a-run)).

## Cancel a run

`run.cancel()` records a durable cancellation request on the run's state
backend and wakes the run's coordinator when one is live in this process.
It is a *request*, not terminal proof: `cancel` returns as soon as the
request is recorded, without waiting for terminal status, so poll
afterwards and inspect the result:

```python
run = ctx.tools.gwas.submit(local_config, max_concurrency=4)

run.cancel()                        # graceful request; then observe:
run.poll_for_completion()
print("final status:", run.status.value)
```

Three outcomes are possible, and only polling distinguishes them:

- **A live coordinator in this process** is woken promptly, stops submitting
  queued steps (recorded `cancelled` without ever being submitted), and
  cancels active steps through the same graceful shutdown an interrupt
  uses. A step that finishes first keeps its real terminal evidence.
- **A live coordinator in another process** observes the request on its next
  control poll of the state backend and performs the same shutdown. Because
  no coordinator is registered in this process, `cancel()` emits a
  `RuntimeWarning` — the request *was* persisted, and the warning exists
  only because v1 cannot tell this case from a dead coordinator.
- **No live coordinator anywhere** (the submitting process died) leaves the
  request durably recorded but honored by nobody: any already-submitted
  remote work is orphaned and still needs operator cleanup — for Google
  Batch steps, cancel them in the console using the persisted `backend_id`.

Cancelling a run that is already terminal is a no-op that records nothing.
`run.cancel(force=True)` escalates the request; see the usage guide's
[Cancel a run](usage.md#cancel-a-run) section for force semantics per
backend — Google Batch has no kill operation stronger than a cancellation
request, so force reissues the request rather than forcing remote
termination.

## Inspect runs from another process

Another process can inspect the persisted state without controlling the run.
Every read goes through a session composed over the same state root:

- **Typed session lookup**: `ctx.get_run(run_id, tool=ctx.tools.gwas)` goes
  through the session's state backend, validates the ID, and returns a
  `ToolRun[GwasResults]` whose projections are read-only (plus the narrow
  `cancel()` request method) only when the persisted tool identity
  matches the supplied handle's tool.
- **Untyped session lookup**: `ctx.get_run(run_id)` resolves the tool identity
  from the persisted run state itself, so the view is untyped
  (`ToolRun[Any]`). `get_results()` follows `open_results`: KING returns
  `None`, and LD pruning returns `LdPruneResults`. PCA, projection, and GRM
  are also `None` there —
  open `PcaResults`, `PcaProjectResults`, or `GrmResults` from
  `run.output_path` for their metadata readers. A run recording an unknown
  tool name stays inspectable and only `get_results()` raises.
- **Listing**: `ctx.get_runs()` returns every published run on the backend as
  one immutable `RunGroup` in the backend's own discovery order — v1 promises
  no sorting.

Lookups only observe persisted state. A looked-up run can still *request*
cooperative cancellation — `observed.cancel()` records the request on the shared state
backend exactly like an in-process cancel, a live coordinator in any process
honors it on its next control poll, and the `RuntimeWarning` above is
emitted when no coordinator is registered in the requesting process:

```python
from empiroar.workflows import JsonRunStateBackend, get_session_context

# The submitting process shares the run ID it received (run.run_id); the
# monitoring process composes its own session over the same state root.
run_id = run.run_id
ctx = get_session_context(
    state_backend=JsonRunStateBackend("/data/workflow-state/gwas-async"),
)

# Typed lookup through the same configured backend:
observed = ctx.get_run(run_id, tool=ctx.tools.gwas)
print(observed.get_status())
observed.poll_for_completion(timeout=3600.0, poll_interval=5.0)

# Untyped lookup: the recorded tool identity selects the results reader:
observed = ctx.get_run(run_id)
print(observed.tool_name)
```

List the runs published on the state root — and keep a typed view with the
handle selector:

```python
from empiroar.workflows.model import ToolRunStatus

group = ctx.get_runs()                          # RunGroup[Any]
for run in group:
    print(run.run_id, run.tool_name, run.status.value)

gwas_runs = ctx.get_runs(tool=ctx.tools.gwas)   # RunGroup[GwasResults]
succeeded = gwas_runs.filter(status=ToolRunStatus.SUCCEEDED)
current = succeeded.refresh()                   # same run IDs, reloaded state
```

`refresh()` reloads exactly the group's own run IDs; a fresh `ctx.get_runs()`
call is what discovers runs published after the snapshot was taken. A run
published but corrupt is skipped with one `RuntimeWarning` naming the run;
empty and partial reservations never appear in listing at all.

## Retrieve results

`get_results()` opens the result root recorded in the run with the tool's
typed reader — a `GwasResults` for GWAS. It does not verify that the run
succeeded, so check the run and step statuses first.

```python
from empiroar.results import phenotypes

run.poll_for_completion()
if run.status.value != "succeeded":
    failed = [step.step_key for step in run.steps if step.status.value == "failed"]
    raise RuntimeError(f"GWAS did not succeed; failed steps: {failed}")

results = run.get_results()
top_hits = (
    results.results
    .filter(phenotypes("height"))
    .sort("p_value")
    .take(10, streaming=False)
)

for hit in top_hits:
    print(hit)
```

`get_results()` follows `open_results`. KING returns `None`. LD pruning
returns `LdPruneResults`.
PCA, projection, and GRM return `None` from that call too, even though
`PcaResults`, `PcaProjectResults`, and `GrmResults` can be opened from
`run.output_path`. Convert export modes (`to != "roar"`) execute but have
no typed reader either: `get_results()` raises a clear `ValueError`
instead of opening a `RoarDataset`. Read their artifacts directly from
`run.output_path`; see the
[usage guide](usage.md#convert-export-runs-have-no-typed-reader).

Results can also be retrieved from a run looked up through the session:

```python
from empiroar.workflows import JsonRunStateBackend, get_session_context

ctx = get_session_context(
    state_backend=JsonRunStateBackend("/data/workflow-state/gwas-async"),
)
reopened = ctx.get_run(run_id)
reopened.poll_for_completion(timeout=3600.0)
results = reopened.get_results()
```

See [the full usage guide](usage.md) for invoker defaults and precedence,
state backend configuration, raw config lists, failure inspection,
interruption behavior, retrieving results, and
the complete Google Cloud Batch prerequisite checklist.

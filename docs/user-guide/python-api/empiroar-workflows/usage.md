# empiroar-workflows examples

`empiroar-workflows` runs generated empiROAR tool configs as native commands —
local subprocesses by default, or one Google Cloud Batch job per step through
`GcpBatchInvoker`. One session-scoped surface accepts any generated config
through per-tool handles: a single config (one unchanged step), a homogeneous
sequence of configs (one step per config under an index key), or GWAS batching
steps from the `GwasBatching` facade. Runs are bounded-concurrency, recorded
in durable JSON state (schema v3), inspectable read-only from another Python
process, cooperatively cancellable through a durable request, and reopen
with the tool's typed results reader — or `None` when `open_results`
binds that tool to `None`. The frozen specs themselves serialize as strict,
versioned JSON documents (see [Save and load run
specs](#save-and-load-run-specs)).

The workflow API is intentionally imperative. `run` — on a run spec or a tool
handle — blocks until every planned step is terminal or interrupt cleanup
completes. `submit` performs the same complete planning synchronously, then
coordinates the run on one dedicated in-process thread and returns an
inspectable run immediately; see [Start a run in the
background](#start-a-run-in-the-background).

## Prerequisites

Install both the native bindings and the workflow package, and ensure the
`empiroar` executable is on `PATH`:

```console
pip install empiroar empiroar-workflows
empiroar --version
```

All examples below use local paths. The output may be read through empiROAR's
normal results API, but workflow run-state storage is local-only.

## High-level layout

There are a handful of important domain concepts that `empiroar-workflows`
exposes:

**Sessions** — `get_session_context(state_backend=None, *, invoker=None)` returns one cached
`SessionContext` per durable backend value: two separately constructed but
equal `JsonRunStateBackend(state_dir=...)` values resolve to the same context
and therefore share one invoker-defaults snapshot. `SessionContext(
state_backend=...)` constructs an isolated context directly, which is how
in-memory state is used — the factory's process-lifetime cache would
otherwise keep an in-memory backend's run state alive forever. A session
owns the state backend, the invoker defaults, and the closed `tools`
registry. A non-`None` `invoker=` is installed as the session default through
`set_default_invoker`; `None` leaves the existing default unchanged.
**Tool handles** — `ctx.tools.gwas`, `ctx.tools.convert`, …: one plain,
non-callable handle per generated tool (hyphenated identities spelled with
underscores, such as `ctx.tools.pca_project`). A handle creates frozen run
specs through the real generated config constructor, executes raw configs,
specs, and batching `Steps` through `run`/`submit`, holds that tool's default
invoker, and serves as the typed selector for run lookup.
**Configs** — generated config classes (`GwasConfig`, `WgrConfig`,
`ConvertConfig`, …) mirror the CLI flags. Every config class carries a `Tool`
descriptor through `Config.tool()`: the tool's unique name, its output path,
its CLI tokens, and its typed results reader. Callers pass the configs
themselves — one config, or one homogeneous list of one generated type.
**Run specs** — `ctx.tools.gwas(...)` returns one frozen
`ToolRunSpec`: the complete generated config, the exact tool, the session's
state backend, and the invoker resolved at creation, all captured once at
spec-creation time. A direct spec execution uses that captured value and falls
back locally when it is `None`. A handle execution treats a spec's `None` as
no contributed invoker and may therefore use tool/session defaults set after
the spec was created. `spec.with_invoker(invoker)` returns a frozen copy bound
to one invoker, and `spec.planned_steps()` previews the single step the spec
executes as, with no state reservation or submission. Every spec also
round-trips as a strict versioned JSON document through
`spec.to_dict()`/`ToolRunSpec.from_dict(...)`
(see [Save and load run specs](#save-and-load-run-specs)).
**Invokers** — provide a mechanism for invoking tools: executing them locally
using a subprocess, or remotely using Google Cloud Batch. Invokers are
agnostic to tools and resolve per handle execution: explicit argument, then
the specs' non-`None` captured invoker, then the current tool default, then the
current session default, then the lazily constructed local subprocess
fallback. Direct spec execution has no current-default levels: it resolves an
explicit argument, its captured invoker, or the local fallback.
**Batching** — an optional config-to-`Steps` facade for GWAS (`GwasBatching`)
that splits a configuration on the sample-set, phenotype, and chromosome
axes. The returned `Steps` collection pairs each derived config with a
human-readable step key and a provenance record, and is handed straight to
`run`/`submit`; omitting it and passing the config itself plans exactly one
unchanged step. Each batch is executed separately using the resolved invoker.
`fit_batch_to_instance=False` (the default) keeps the scalar
`phenotypes_per_batch` chunk size. When it is on, each requested chromosome's
phenotype batches are sized at plan time against the conservative
`min_fallback_vcpus` vCPU tier (one tier-sized chunk per chromosome, from the
published GRCh38 modifier table) and each group's overflow is emitted as
additional steps, so every persisted step already carries a complete
phenotype list that fits the tier; `GwasPhenotypeStrategy` then rewrites
only coverage-neutral argv (`--threads` and the `gc_batch/machine_type=`
tag/env) from the drawn C4 sibling before submit. Batch runs the rewritten
command with the full planned `--phenotypes` list; walk members that cannot
fit a step's complete list are skipped (a drawn machine below the floor is
skipped with a warning and the floor-tier walk continues), and a step no
machine can carry fails loudly — phenotypes are never truncated. Because the
chunk is sized against the floor, the plan's step count is the
floor-to-pool gap made concrete: a floor below the pool's smallest
working machine multiplies small steps and under-utilizes larger members.
Set `min_fallback_vcpus` to the smallest machine you expect to accept
placements.
Other tools have no batching facade: pass a raw list of configs instead.
**Run discovery** — the read side of a session: `ctx.get_run(run_id)` loads
one published run untyped (the recorded tool identity selects the results
reader), `ctx.get_run(run_id, tool=ctx.tools.gwas)` types the view by the
supplied handle's tool, and `ctx.get_runs()` returns one eager immutable
`RunGroup` snapshot of every run published on the backend, in the backend's
own deliberately unsorted discovery order. `RunGroup.for_tool` and
`filter(status=...)` select from cached snapshots into new groups, `get`
addresses one member by run ID, and `refresh()` reloads exactly the group's
membership — rediscovery always takes a fresh `get_runs` call.
**The coordinator (internal)** — the generic machinery for executing tools.
Each `run`/`submit` call builds one fresh internal coordinator over the
resolved invoker and the execution backend; the coordinator reads everything
tool-specific from the configs' own `tool()` descriptors.

## Run one command

`get_session_context()` composes the default durable session. A bare config
plans exactly one unchanged step:

```python
from empiroar.core import GwasConfig
from empiroar.results import GwasResults
from empiroar.workflows import JsonRunStateBackend, get_session_context

config = GwasConfig(
    genetic_data="/data/study/genotypes.roar",
    phenotype_data="/data/study/phenotypes.parquet",
    output="/data/results/gwas",
    sample_set={"all": "/data/study/all.samples"},
    phenotypes=["height"],
    target_chromosomes=["chr1"],
    write_mode="error-if-exists",
)

# One durable session owns one state backend; every non-dry run it executes
# gets its own <state_dir>/<run_id> directory.
ctx = get_session_context(
    state_backend=JsonRunStateBackend("/data/workflow-state"),
)

# Compose the frozen spec and block until the run is terminal:
spec = ctx.tools.gwas(
    genetic_data="/data/study/genotypes.roar",
    phenotype_data="/data/study/phenotypes.parquet",
    output="/data/results/gwas",
    sample_set={"all": "/data/study/all.samples"},
    phenotypes=["height"],
    target_chromosomes=["chr1"],
    write_mode="error-if-exists",
)
run = spec.run()

# Or execute the raw config through the handle, the same blocking way:
run = ctx.tools.gwas.run(config)

print(run.run_id)
print(run.status.value)
print(run.steps[0].status.value)
```

WGR, Convert, and every other generated config use the same session and the
same calls — the tool identity, output location, CLI tokens, and typed reader
all travel with the config through `type(config).tool()`.

The conditional GWAS wrappers (`run_gwas_conditional`,
`run_gwas_conditional_loci`) are not tool-handle runs: they remain their own
entrypoints and are called with their config directly.

### Run a list of configs

Pass a homogeneous sequence of one generated config type to the tool handle;
raw configs and specs of that tool mix freely in one call. Each config becomes
its own independently scheduled step under the positional index key
`{tool}-{index:05d}`; repeated or equal config values are legal, so the key
encodes position, never config content. Every step must write the same output
path:

```python
from empiroar.core import ConvertConfig

chroms = ["chr1", "chr2", "chr3"]
run = ctx.tools.convert.run(
    [
        ConvertConfig(
            output="/data/study/genotypes.roar",
            bed=f"/data/plink/{c}.bed",
            bim=f"/data/plink/{c}.bim",
            fam="/data/plink/samples.fam",
        )
        for c in chroms
    ],
    max_concurrency=5,
)

for step in run.steps:
    print(step.step_key, step.status.value)  # convert-00000, convert-00001, ...
```

A mixed list of raw configs and specs schedules the same way — each spec is
unwrapped to its config, and the specs' captured invokers must all be the same
object unless an explicit `invoker=` overrides them:

```python
run = ctx.tools.gwas.run([config, spec])    # one run, two steps
```

Mixed config types, empty input, differing output paths, a spec for another
tool, and a spec whose snapshotted state backend differs from the session's
are rejected synchronously during preflight — before any run state is created
or anything is submitted. (A type checker may infer a union reader for a
mixed list; the runtime rejects it regardless.)

### Retrieving results

`get_results()` opens the run's recorded output with the tool's typed reader:

```python
results: GwasResults = run.get_results()
df = results.results.filter(...).to_pyspark()
df.show()
```

The reader is a property of the tool, not a caller choice: GWAS returns
`GwasResults`, WGR returns `WgrResults`, and the four roar-writing tools
(convert, variant-filter, sample, burden) return `RoarDataset`.
`get_results()` follows `open_results`, so KING returns `None` and LD
pruning returns `LdPruneResults`. PCA, projection, and GRM also return `None` from that call;
`PcaResults`, `PcaProjectResults`, and `GrmResults` are opened from
`run.output_path`, not through the workflow table.
See [Convert export runs have no typed reader](#convert-export-runs-have-no-typed-reader).

### Chain one run into the next tool

The reader `get_results()` returns can stand in for a path string on the next
config's input field, so one run flows into the next without hand-copying
paths:

```python
raw = ctx.tools.convert.run(convert_config).get_results()  # RoarDataset
spec = ctx.tools.variant_filter(
    input=raw,
    output="/data/study/filtered.roar",
    max_missing=0.025,
)
filter_run = spec.run()
```

Reader objects represent an output location of a tool, and can be used as an input to downstream tools. The table below describes tool output types and the tool arguments that accept them:
| Reader | Accepted on |
|---|---|
| `RoarDataset` | `genetic_data` of gwas, wgr, pca, pca-project, grm, king, ld, ld-prune, ld-clump, sample-qc, and variant-qc; `reference_genetic_data` of pca-project; `input` of convert, variant-filter, sample, and burden |
| `WgrResults` | gwas `loco_root` |
| `GwasResults` | meta `gwas_output`; ld-clump `gwas_results` |

### Input provenance

A config constructed with readers records its lineage in a read-only
`input_provenance` mapping, one `{kind, path, tool, run_id, workflow_run_id}`
record (`InputRef`) per annotated field that received a reader. The record is
persisted through the step's `tool_config` and survives reopening the run:

```python
step = filter_run.steps[0]
step.input_provenance
```

`tool` is the producing tool's name, `workflow_run_id` is the upstream
workflow run, and `run_id` is the upstream native run id. Provenance never
reaches argv, and a `to_dict()` round trip rejects an entry whose path no
longer matches the field value, so persisted lineage cannot go silently
stale.

### State backends and workspaces

**State backend**: the session owns one reusable `RunStateBackend`, configured
at session construction, never per call. `JsonRunStateBackend(state_dir=...)`
(the default) stores durable JSON state under its local root, reserving
exactly `<state_dir>/<run_id>` per non-dry run. A run ID is generated fresh
for every run; the reservation is atomic, so an existing directory — even an
empty one — is never deleted or overwritten, and a duplicate ID
raises `FileExistsError`. An `InMemoryRunStateBackend()` performs no
filesystem operation at all: its runs are visible only through the same
backend instance and evaporate with the process (no eviction is provided).
There is no automatic cleanup of completed or failed state.

Two ways to hold a session over these backends:

- `get_session_context(state_backend=...)` caches one context per backend
  *value* for the process lifetime, so equal durable backends share one
  context and its invoker defaults. This factory is for durable backends.
- `SessionContext(state_backend=InMemoryRunStateBackend())` constructs an
  isolated context directly — the in-memory pattern, because the factory's
  process-lifetime cache would keep in-memory run state alive forever.

**Workspace**: `SubprocessInvoker(workspace_dir=...)` owns the local root
under which each step's working directory and logs are reserved —
`<workspace_dir>/<run_id>/<encoded-step-key>/{stdout.log, stderr.log}` — and
the state backend choice never changes it. The recorded `stdout_location`
and `stderr_location` on each step are the authoritative log paths.

## Distributed analyses on GCP Batch

Batching is call-first: calling the GWAS handle returns a
batchable spec, and `.batched(...)` attaches one validated `GwasBatching`
options value to a new frozen spec. The options are validated immediately
through the real model (an unknown or invalid field raises at composition
time), and running the spec executes exactly the validated split.

```python
from empiroar.workflows import GcpBatchInvoker, JsonRunStateBackend, get_session_context
from empiroar.workflows.invokers.gcp.batch import GoogleBatchOverrides

invoker = GcpBatchInvoker(
    region="us-central1",
    machine_type="c4-highcpu-16",
    disk_type="hyperdisk-balanced",
    disk_size_gb=100,
    job_profile="all-of-us",
    logs_bucket="batch-logs",
    overrides=GoogleBatchOverrides(
        project_id="wb-gcp-project-id",
        docker_image="empirico/empiroar:latest",
    ),
)

ctx = get_session_context(
    state_backend=JsonRunStateBackend("/data/workflow-state"),
)

# calling the handle carries the generated constructor's own signature;
# .batched(...) carries the GwasBatching fields verbatim.
spec = ctx.tools.gwas(
    genetic_data="/data/study/genotypes.roar",
    phenotype_data="/data/study/phenotypes.parquet",
    output="/data/results/gwas-batched",
    sample_set={
        "AFR": "/data/study/afr.samples",
        "EUR": "/data/study/eur.samples",
    },
    phenotypes=["height", "bmi", "ldl"],
    target_chromosomes=["chr1", "chr2"],
    write_mode="error-if-exists",
).batched(
    sample_sets_per_batch=1,
    phenotypes_per_batch=1,
    chroms_per_batch=1,
)

# Side-effect free: inspect the split's keyed steps before executing.
planned = spec.planned_steps()

run = spec.run(invoker=invoker, max_concurrency=4, print_progress=True)

for step in run.steps:
    print(step.step_key, step.status.value, step.stderr_location)
```

This example plans 12 commands: two sample-set chunks, three phenotype chunks,
and two chromosome chunks.

Alternatively, a list of run configs can be generated and passed directly to a tool execution function:
```python
from empiroar.workflows.tools.gwas.gwas import GwasBatching

steps = GwasBatching(
    sample_sets_per_batch=1,
    phenotypes_per_batch=1,
    chroms_per_batch=1,
).split(spec.config)

run = ctx.tools.gwas.run(steps, invoker=invoker, max_concurrency=4)
```

## Inspect an active run from another process

`run` blocks in the submitting process and `submit` coordinates on a
background thread, but either way another process can inspect the JSON state
while commands are running. All read access goes through a session
reconstructed over the same state root:

- **`ctx.get_run(run_id, tool=ctx.tools.gwas)`** is the typed session lookup:
  it validates the 32-lowercase-hex ID before touching the backend, loads a
  read-only execution context through the session backend's reader, and
  returns a `ToolRun` typed by the supplied handle's tool — only when the
  persisted `tool_name` equals that tool's identity. It carries no
  repository or transition capability and no completion observer; its
  run/step projections stay read-only apart from the narrow `cancel()`
  request method ([Cancel a run](#cancel-a-run)).
- **`ctx.get_run(run_id)`** is the untyped lookup: the run's recorded tool
  identity selects the typed reader through the closed `tool_by_name`
  lookup and the tool-to-reader table behind `open_results`. A gwas run
  reopens with `GwasResults`, a convert run with `RoarDataset`, and a
  tool bound to `None` in `open_results` reopens with `get_results()` returning `None`.
  A run whose recorded tool name no generated tool has still opens —
  status, steps, and plan metadata stay inspectable — and only
  `get_results()` raises a clear `ValueError` for it; no dynamic import
  ever runs.

Both lookups only observe persisted state. Their one control surface is the
cooperative cancellation request in [Cancel a run](#cancel-a-run). For a monitored run,
the typed lookup names the tool the submitted process planned with:

```python
from empiroar.workflows import JsonRunStateBackend, get_session_context

# Reconstruct a session over the same state root and look the run up by ID.
run_id = "<the 32-hex run ID the submitted process printed>"
ctx = get_session_context(
    state_backend=JsonRunStateBackend("/data/workflow-state"),
)
run = ctx.get_run(run_id, tool=ctx.tools.gwas)

print(run.status.value)
for step in run.steps:
    print(step.step_key, step.status.value, step.process_id)

# Reload one coherent snapshot after the writer records more transitions.
run.refresh()
print(run.status.value)
```

`ToolRun` and `StepRun` projections are read-only over persisted evidence:
the plan, exact command tokens, timestamps, log locations, and terminal
outcomes recorded by the coordinator are never mutated through a view.
`ToolRun` adds exactly one control method — `cancel()` — which records a
request and never writes step or run state.

A step's status timestamps (`queued_at` … `unknown_at`) are UTC **observations**
— when the workflow recorded the status — kept non-decreasing even if the
local clock reads backwards (`step.timestamp_semantics == "observation"`). Backend
timing is separate evidence on the same step: `backend_started_at` /
`backend_finished_at` / `backend_updated_at` are the backend's own
measurements (UTC-normalized, or `None` when unusable or unsupplied) and never
feed the observation timeline; `duration_seconds` derives only from a usable
non-negative `backend_started_at`/`backend_finished_at` pair. Google Batch
supplies only `backend_updated_at` — the job resource's `update_time`, which
is not an execution finish time — so Batch steps have no duration and no
execution start/finish evidence.

## Cancel a run

`ToolRun.cancel(force=False)` requests cooperative cancellation of any run
coordinated through a state backend. It is a *request*, never terminal
proof. Record the request, then poll and inspect:

```python
run = ctx.tools.gwas.submit(steps, max_concurrency=4)

run.cancel()                          # request; returns before terminal
run.poll_for_completion(timeout=300.0)
print(run.status.value)               # terminal — inspect, don't assume
```

`cancel` first refreshes the run. A run that is already terminal is a
no-op: no request is recorded and no status changes. Otherwise the request
is recorded durably on the run's state backend, a live coordinator for the
run in this process is woken, and `cancel` returns as soon as the request
and the local signal are set — without waiting for terminal status and
without claiming anything was cancelled. Observe the outcome through
`poll_for_completion()` or `get_status()`; a completion race may
legitimately persist an active step's actual terminal evidence instead of a
cancelled status, and that evidence wins.

`force` must be an exact boolean (`True`/`False`; `1`/`0` are rejected).
Escalation semantics are owned by the invoker backend:

- **Local subprocess steps.** A graceful cancel delivers `SIGTERM` to the
  process group and waits `grace_seconds` before `SIGKILL`; `force=True`
  skips the grace period. Direct children are always reaped before the
  cancel returns.
- **Google Cloud Batch steps.** The Batch API exposes no kill operation
  stronger than a cancellation request. `force=True` only reissues an
  already accepted request; it does not and cannot force remote
  termination. Each cancellation waits for terminal evidence bounded by
  `cancellation_timeout_seconds` (default 300), and a job whose terminal
  state cannot be established in time is recorded `unknown` with its full
  `backend_id` — never a false `cancelled`.

### Who honors the request

Three situations are possible, and only polling distinguishes them:

1. **A live coordinator in this process** — the run's own `run`/`submit`
   return value or any view of the same run. The local wake-up is honored
   within the coordinator's poll cadence (about one second): submission
   stops, unsubmitted queued steps are marked `cancelled`, and active
   steps go through the same graceful/forced cancel-and-record path an
   interrupt uses — never marked cancelled before the invoker reports
   terminal evidence.
2. **A live coordinator in another process.** The request is recorded on
   the shared state backend, and that coordinator observes it on its next
   control poll (once per scheduling pass, about one second) and performs
   the same shutdown. Because no coordinator is registered in the
   requesting process, `cancel()` emits a `RuntimeWarning`.
3. **No live coordinator anywhere.** The request stays durably recorded
   and is honored by nobody.

Cases 2 and 3 are the v1 ambiguity: without a lease there is no way to
prove a coordinator dead or alive from the requesting process, which is
why case 2 warns rather than raises — the warning never means the request
failed to persist; it means this process cannot prove who will observe it.
If the coordinator died after submitting remote work (case 3), those jobs
are orphaned and deferred recovery does not exist in v1: an operator must
follow up — for Google Batch, cancel the job in the console using the
step's persisted `backend_id`. A request that arrives while the coordinator
is already mid-shutdown or terminal simply has no remaining effect.

Every public run source attaches the capability: runs returned by
`run`/`submit`, `ctx.get_run(...)` lookups, `ctx.get_runs()` members, and
`RunGroup.refresh()` results. A `dry_run=True` preview uses private
in-memory state and is never registered with a backend, so it has no
cancellation capability — `cancel()` on a dry run raises
`InvalidConfigurationError`.

## List published runs

`ctx.get_runs()` discovers every run published on the session's state
backend and returns one eager, immutable `RunGroup`: a read-only sequence of
`ToolRun` views in the backend's own discovery order. The order is
deliberately unspecified in v1 — the backend reports its own native order and
nothing sorts it — so never rely on a run's position in a group.

```python
from empiroar.workflows import JsonRunStateBackend, get_session_context
from empiroar.workflows.model import ToolRunStatus

ctx = get_session_context(
    state_backend=JsonRunStateBackend("/data/workflow-state"),
)

group = ctx.get_runs()                         # RunGroup[Any]
for run in group:
    print(run.run_id, run.tool_name, run.status.value)

# Selectors:
any_gwas = ctx.get_runs(tool="gwas")           # string selector: RunGroup[Any]
gwas = ctx.get_runs(tool=ctx.tools.gwas)       # handle selector: RunGroup[GwasResults]

# Group operations over the cached snapshot:
succeeded = gwas.filter(status=ToolRunStatus.SUCCEEDED)   # new RunGroup[GwasResults]
run = succeeded.get(run_id)                    # the member with that ID
current = succeeded.refresh()                  # same IDs, reloaded state
```

**Selectors.** `tool="gwas"` matches the recorded tool name and stays
untyped; `tool=ctx.tools.gwas` matches the handle's tool identity and
preserves that handle's results type (`RunGroup[GwasResults]`).
`group.for_tool(...)` applies the same two selector shapes to an existing
group.

**Snapshot semantics.** A group is one eager immutable snapshot: `filter` and
`for_tool` read each member's cached snapshot — never the backing state —
and return new groups; the original is never mutated. `get(run_id)` returns
the unique member recording that identity and raises `KeyError` when this
snapshot has no such run, including a filtered-out run or one published
after the snapshot was taken.

**Refresh is not rediscovery.** `group.refresh()` reloads exactly the
group's own run IDs from state — so a run driven to a terminal status by
its writing process is observed — but it never discovers runs published after
the snapshot was taken. Call `ctx.get_runs()` again for a fresh discovery
snapshot. A member that became corrupt since discovery fails loudly from
`refresh()` instead of being silently dropped.

**Partial versus corrupt state.** Listing reports only fully published runs:
an empty or partially initialized reservation (no published `run.json` yet)
is silently absent — no warning, because it was never a run. A run whose
publication marker exists but whose state cannot be opened coherently is
skipped with one `RuntimeWarning` carrying the run ID and the backend, so
one corrupt run never breaks the whole listing; that run still fails loudly
when addressed directly through `ctx.get_run(run_id)`.

**`open_results` `None` versus unknown tools.** A run whose tool is bound to
`None` in `open_results` (KING, and also PCA, projection, and GRM) is a
normal member whose `get_results()` returns `None`. LD pruning is not in
that set: it returns `LdPruneResults`. PCA,
projection, and GRM still have metadata readers — `PcaResults`,
`PcaProjectResults`, and `GrmResults` — opened from `run.output_path`. A
run recording a tool name no generated tool has is still listed and fully
inspectable; only its `get_results()` raises. Discovery never hides a run
because its tool is unknown.

## Save and load run specs

A `ToolRunSpec` is a frozen value, so it stores and reloads as a strict,
versioned JSON document — no pickle, no generated-file formats:

```python
import json

spec = ctx.tools.gwas(
    genetic_data="/data/study/genotypes.roar",
    phenotype_data="/data/study/phenotypes.parquet",
    output="/data/results/gwas",
    sample_set={"all": "/data/study/all.samples"},
    phenotypes=["height"],
    target_chromosomes=["chr1"],
    write_mode="error-if-exists",
)

document = spec.to_dict()                  # plain JSON-compatible dict
with open("/data/plans/gwas-run.json", "w") as handle:
    json.dump(document, handle)
```

```python
# Later — possibly in another process or on another machine:
import json

from empiroar.workflows.specs import ToolRunSpec

with open("/data/plans/gwas-run.json") as handle:
    spec = ToolRunSpec.from_dict(json.load(handle))

spec.planned_steps()                       # same plan, no execution
run = spec.run(invoker=invoker)            # executes like any spec
```

The document always carries exactly this outer shape, with
`schema_version` starting at 1:

```python
{
    "schema_version": 1,
    "tool_name": "gwas",
    "config": {...},                        # the complete generated config dict
    "batching": None | {"type": "GwasBatching", "options": {...}},
    "invoker": None | {"type": "SubprocessInvoker" | "GcpBatchInvoker", ...},
    "state_backend": {"type": "JsonRunStateBackend",
                      "state_dir": "/data/workflow-state"},
}
```

The spec schema version is independent of the run-state schema (v2) a
coordinator persists: one describes a specification before any run exists,
the other describes recorded run state, and they evolve separately.

**Why JSON.** A JSON document is portable across hosts and Python versions,
inspectable as plain data, and safe to decode: decoding never executes
code. Pickle was rejected precisely because it executes code while
decoding, is Python-version-sensitive, and obscures what is persisted.

**Strict decoding.** `from_dict` checks the exact outer key set, the exact
nested key sets, and the exact integer `schema_version` before constructing
anything. Every reference resolves through a closed decoder: the tool name
through the same closed registry behind `ctx.tools` (a name outside it is
rejected, never imported), the invoker through the built-in invoker
registry, batching through the one `GwasBatching` model, and the state
backend through the durable JSON backend's public constructor. The config
is rebuilt through the tool's own generated config class, and batching and
invoker values are rebuilt through their public models. Constructor signature
and model-validation failures are normalized to `InvalidConfigurationError`,
so callers have one predictable malformed-document contract. All rejections
happen during decode — before any run state is created and before any
credential could be consulted. Decoding never creates or consults a
`SessionContext`: the reconstructed JSON backend becomes the spec's
snapshotted backend directly.

**Typing.** `from_dict` returns `ToolRunSpec[Any, Any]` because the tool
identity comes from the document; typed construction always remains
`ctx.tools.<tool>(...)`.

**What serializes.** An unresolved invoker (`invoker: None`) records
`null` and stays unresolved — serializing and decoding a spec never needs
the local `empiroar` binary, and the local fallback is constructed only if
the restored spec actually executes without any other invoker. A captured
built-in invoker records its own self-describing config: a
`SubprocessInvoker` entry carries the recorded local executable, grace
period, and workspace root; a `GcpBatchInvoker` entry carries the flat
project/machine/network settings, including the instance pool and SPOT
fields, and decodes without resolving any credential (the Google client
stays lazy until a real submission). `from_config` requires those keys. Only
the two built-in invokers and the durable `JsonRunStateBackend`
serialize: `to_dict()` on a spec snapshotted on an
`InMemoryRunStateBackend`, a custom state backend, or carrying a custom
invoker raises `TypeError` naming the unsupported concrete type — an
in-memory backend is process-local and could never be honored on decode.

**Machine-local paths.** The paths inside a document — the normalized
`state_dir`, and for a captured local invoker the `empiroar_binary` and
`workspace_dir` — are machine-local values recorded verbatim. A document
replays on a machine where those locations mean the same thing; decoding
does not translate them. Decoding a `SubprocessInvoker` revalidates that
the recorded executable still exists and is executable, because a config
recorded on one host may be replayed on another where the binary moved or
vanished. Data paths inside the config (`genetic_data`, `output`, …) are
the tool's own values and follow the tool's own path conventions.

**Batching.** Only the batchable GWAS tool records a `batching` entry; a
document carrying one for any other tool is rejected. The options dump is
the `GwasBatching` model's own JSON form, so the restored spec plans and
executes exactly the split the original would.

## Start a run in the background

`submit` takes exactly the same input and keyword arguments as `run`, on a
spec or a tool handle. Planning, validation, backend reservation, and
repository initialization all complete synchronously in the caller — an
invalid invoker setting, mixed or empty steps, or an invalid plan raises right
there and starts nothing. After that, one dedicated coordinator thread runs
the same coordination `run` uses, and `submit` returns an inspectable run as
soon as the thread has started:

```python
from empiroar.workflows import JsonRunStateBackend, get_session_context
from empiroar.workflows.tools.gwas.gwas import GwasBatching

ctx = get_session_context(
    state_backend=JsonRunStateBackend("/data/workflow-state"),
)
run = ctx.tools.gwas.submit(
    GwasBatching(
        sample_sets_per_batch=1,
        phenotypes_per_batch=1,
        chroms_per_batch=1,
    ).split(config),
    max_concurrency=4,
)

print(run.get_status())
```

The returned run and the JSON run-state directory stay inspectable while the
coordinator submits and polls. Ordinary native failures still become failed
steps and a failed run; the caller does not receive them as exceptions.

### Run several workflows concurrently

Every `run`/`submit` call builds one fresh internal coordinator over the
resolved invoker and the session backend — the session and its handles hold no
execution state, so any number of calls, including concurrent ones, compose
freely through one session. The coordinator instance is immutable (its
invoker and backend are fixed at construction), invoker defaults are stored as
one immutable snapshot replaced under a lock (setters copy-and-swap; spec
creation and handle execution read exactly one snapshot), and backend
reservation remains atomic and locked. Concurrent runs are supported when,
and only when, each run owns its resources:

- a **unique run ID reserved through the state backend**: every non-dry run
  initializes one fresh repository under its own generated run ID, and the
  backend reserves that ID atomically (the JSON backend across processes
  sharing a root, the in-memory backend per instance). A duplicate or
  already-published run ID raises `FileExistsError` and is never overwritten
  or shared, so two runs can never reuse one run's state;
- **distinct, safe scientific output ownership**: no two concurrent runs may
  write the same partition of the same output root — use distinct output
  roots, or shared-root GWAS batches whose disjoint
  `(sample_set_id, phenotype_id, chromosome)` partitions are proven at
  preflight. A multi-step raw list must write one shared output path by
  construction, and the caller owns the safety of that choice;
- **a thread-safe invoker driven through distinct handles**: each accepted
  submission returns one handle owned exclusively by its step's coordinator,
  and the `Invoker` contract requires backends to be thread-safe for
  concurrent lifecycle calls on distinct handles; one handle is never driven
  by two coordinators at once.

`run` coordinates in the calling thread, `submit` on one dedicated non-daemon
thread per run, and a `KeyboardInterrupt` is call-scoped: it cancels only the
run coordinated in the interrupted caller thread, never a concurrently
submitted run owned by another thread. Separate sessions (or explicit
per-call `invoker=` arguments) are always safe and remain the simplest way to
keep runs apart, but they are not required for concurrency.

## Poll status, timeouts, and completion

`get_status()` refreshes once and returns the stable status document; ordinary
`status`/`steps` properties reflect the cached snapshot until `refresh()` is
called explicitly:

```python
status = run.get_status()
print(status["status"])       # e.g. "running"
print(status["step_counts"])  # e.g. {"queued": 0, ..., "running": 3, ...}
```

The exact schema is:

```python
{
    "run_id": run.run_id,          # string
    "tool_name": run.tool_name,    # string
    "status": run.status.value,    # aggregate ToolRunStatus value
    "step_counts": {               # every InvocationStatus in enum order
        "queued": 0,
        "submitted": 0,
        "running": 0,
        "succeeded": 0,
        "failed": 0,
        "cancelled": 0,
        "unknown": 0,
    },
}
```

`step_counts` always contains all seven keys with integer counts, including
zeros, so consumers never have to guess at absent statuses. The document is
plain JSON (`json.dumps`-safe strings, integers, and nested dictionaries) and
requires no new persisted schema.

`poll_for_completion(*, timeout=None, poll_interval=1.0)` refreshes until the
run is terminal and returns the same `ToolRun`:

```python
run.get_status()    # each call refreshes its projection
run.poll_for_completion(timeout=3600.0, poll_interval=1.0)
print(run.status)   # terminal
```

A timeout never cancels: `timeout` must be `None` or a finite non-negative
number of seconds, `poll_interval` a finite positive number, and invalid
values (`bool`, strings, NaN, infinities, negative timeouts, zero/negative
intervals) raise `ValueError` before observing anything. A zero timeout makes
one immediate observation and succeeds only if the run is already terminal.
On expiry the built-in `TimeoutError` is raised and the coordinator, the
processes, and the durable state are left exactly as they were — the wait can
simply be repeated:

```python
try:
    run.poll_for_completion(timeout=300.0, poll_interval=5.0)
except TimeoutError:
    print(run.get_status())  # still nonterminal; nothing was cancelled

run.poll_for_completion(timeout=3600.0, poll_interval=1.0)  # retry
```

### Started versus reopened runs

A locally submitted run carries a private in-process completion observer, so
`poll_for_completion()` returns only when **both** a refreshed durable
snapshot is terminal **and** the coordinator thread has completed
successfully. If the background coordinator escapes with an exception —
invalid invocation polling, persistence failure after launch, and the like —
the original exception is re-raised from `poll_for_completion()` (promptly,
even while queued steps remain nonterminal), one `tool_execution_failed` ERROR
record is emitted, and repeated calls re-raise the same retained exception.

A run looked up through the session — `ctx.get_run(run_id)` or
`ctx.get_run(run_id, tool=...)`, including every member of a `RunGroup` —
has **no** local completion observer:
it polls durable state only and returns as soon as a refreshed snapshot is
terminal. If the writing process dies before recording a terminal state, the
reopened run cannot learn the writer's exception — it keeps refreshing
(possibly forever with `timeout=None`) and can only time out:

```python
from empiroar.workflows import JsonRunStateBackend, get_session_context

reopened = get_session_context(
    state_backend=JsonRunStateBackend("/data/workflow-state"),
).get_run(run_id)
reopened.poll_for_completion(timeout=600.0, poll_interval=5.0)
```

Prefer the run returned by `submit()` for error propagation, and treat
session lookups and listings as observation-only views.

## Read available results before completion

`get_results()` constructs the run's tool-bound reader — `GwasResults` for a
gwas run, `WgrResults` for a wgr run, `RoarDataset` for any of the four
roar-writing tools, `None` when `open_results` binds the tool to `None` — for the recorded
output root regardless of whether the run is active, succeeded, or partially
failed:

```python
from empiroar.workflows import JsonRunStateBackend, get_session_context

ctx = get_session_context(
    state_backend=JsonRunStateBackend("/data/workflow-state"),
)
run = ctx.get_run(run_id)
results = run.get_results()

# Refresh state separately when deciding whether the result set is complete.
run.refresh()
print(run.status.value)
```

Calling `get_results()` is not a completeness check. During an active or failed
run, the reader exposes only the valid partitions currently present at the
output root. Check `run.status` and every `step.status` before treating the
result set as complete.

### Convert export runs have no typed reader

Convert export modes — any `to != "roar"`, e.g. `to="plink"` —
plan and execute under the generic contract like any other config. But the
only Convert reader is `RoarDataset`, which reads ROAR datasets; PLINK/VCF/
BGEN/PGEN export output is not a ROAR dataset. A run of export configs
therefore returns a `ToolRun[RoarDataset]` whose `get_results()` **cannot
read the export output** — it raises `ValueError` before attempting to open a
`RoarDataset`. Export artifacts must be read directly from `run.output_path`.
This check reads the persisted step configs, so reopened runs behave the same
regardless of completion status. Export runs execute and are recorded like any
other run.

## Read run logs

Every planned step records a durable, unique log identity and writes its run
log to ``{output_root}/logs/{command}_run__{run_id}.log``, uploaded to cloud
outputs in segmented parts and published as one final object. Both a
submitted and a reopened run expose the log surface; a plan
without a recorded id reports ``identity_unavailable`` and can be addressed
with ``with_log_location(uri)``.

```python
run = ctx.tools.gwas.submit(configs)          # or ctx.get_run(run_id)
step = run.steps[0]

for line in step.get_logs():                  # frozen snapshot now
    print(line)
for line in step.follow_logs(timeout=600):    # streams until terminal+drained
    print(line)
step.print_logs(tail=200, follow=True, timeout=600)          # console, prefixed
step.display_logs(max_lines=1000)             # notebook, bounded, escaped
print(step.get_log_status())                  # LogStatus availability/detail

local = step.download_logs("step-a.log")      # raw snapshot, atomic no-clobber
export = run.download_logs("logs-export/")    # {encoded}.log + manifest.json
```

### Upload latency

Cloud logs arrive in parts roughly every 45 s (or 8 MiB, whichever comes
first) and are published as the final object when the step ends. A viewer
that started before the first part simply reports ``waiting`` until bytes
arrive; following then streams them with the reader's internal refresh
minimums (5 s cloud, 1 s local).

### Snapshots, following and limits

A snapshot is frozen when iteration starts: later parts or writes are not
included, and the unterminated trailing fragment is emitted once. `follow_*`
stay bounded — per-attempt retries, a poll deadline and a 60 s final drain —
and end normally once the step is terminal and drained. A `timeout` raises
`TimeoutError` after flushing what was read; it never cancels or changes
execution, and a `KeyboardInterrupt` never cancels a run either.

Availability states, in order of "most complete":

| Availability | Meaning |
| --- | --- |
| `waiting` | Not terminal, nothing uploaded yet |
| `streaming` | Bytes available, not terminal |
| `complete` | Final object (or local file) after terminal state |
| `parts_only` | Terminal: only segmented parts remain (cancel/kill or failed publish) |
| `not_produced` | Terminal, nothing was ever written |
| `incomplete` | A deadline cut reading short; bytes so far are kept |
| `disabled` | Logging disabled with `no_log` |
| `identity_unavailable` | No recorded id; `with_log_location` can override |

### Export semantics and the manifest

`download_logs` copies raw bytes — no decoding — through a staged,
`fsync`ed temp file. `overwrite=False` publishes with an atomic hard-link
no-clobber (`FileExistsError` on conflict; `LogExportError` where the
destination filesystem cannot hard-link). `overwrite=True` uses atomic
replacement. A run export writes `{percent-encoded step_key}.log` per step
and `manifest.json` last; the manifest is the only certification and records
each file's `bytes`, streaming `sha256`, availability, step status and
`complete` flag (true only for `complete`). A failure mid-export leaves no
manifest, so a partial export is never certified.

### Reopening limits

Reopening loads durable state and log identities only. A nonterminal
reopened run whose writer died has no completion observer — `follow_logs` or
`poll_for_completion` keeps the bounded waiting until you pass a `timeout`.

### Default image

When `docker_image` is omitted, `GcpBatchInvoker` defaults to
`empirico/empiroar:<package version>`, with each `+` in the version translated to `_`.
That tag is published only for released versions. A development install (a version
such as `0.3.1.dev8+g89ec6bcc`) has no matching public image, so set `docker_image`
explicitly.

### Minimum image version

Use a container image that supports workflow-assigned analysis run IDs.
With older images that lack this support, tools exit at startup with code 2.

## Inspect failures

Ordinary native failures do not make `run` raise. Independent queued work
continues, and the returned run records the failed steps:

```python
from empiroar.workflows import JsonRunStateBackend, get_session_context

ctx = get_session_context(
    state_backend=JsonRunStateBackend("/data/workflow-state"),
)
run = ctx.tools.gwas.run(
    steps,
    max_concurrency=4,
)

for step in run.steps:
    if step.status.value == "failed":
        print("step:", step.step_key)
        print("exit code:", step.exit_code)
        print("signal:", step.termination_signal)
        print("stderr:", step.stderr_location)
        if step.error is not None:
            print("error:", step.error.type_name, step.error.message)
```

Infrastructure failures, such as an inability to persist state after launch,
are different: with `run` the coordinator cancels and reaps its owned
children before raising in the caller. With `submit` the same cleanup runs on
the coordinator thread, and the original exception is re-raised from
`poll_for_completion()` (see [Started versus reopened
runs](#started-versus-reopened-runs)).

## Select an explicit empiROAR binary and workspace

Use `SubprocessInvoker` when the executable is not resolved from `PATH`, when
the cancellation grace period should be changed, or when step workspaces and
logs need a dedicated root independent of run state:

```python
from empiroar.workflows import JsonRunStateBackend, get_session_context
from empiroar.workflows.invokers.local.subprocess import SubprocessInvoker

invoker = SubprocessInvoker(
    empiroar_binary="/opt/empiroar/bin/empiroar",
    grace_seconds=15.0,
    workspace_dir="/data/gwas-workspaces",
)

ctx = get_session_context(
    state_backend=JsonRunStateBackend("/data/workflow-state"),
    invoker=invoker,                        # session default for every run
)
run = ctx.tools.gwas.run(steps, max_concurrency=4)
```

The workspace root defaults to `/tmp/.empiroar/workflows/subprocess-workspaces`
and is distinct from the JSON state root by construction: each step gets
`<workspace_dir>/<run_id>/<encoded-step-key>/` with its own `stdout.log` and
`stderr.log`, and those recorded locations are authoritative regardless of
where run state lives. The default is stored in its symlink-resolved physical
form because the workspace walk opens every path component without following
symlinks: on macOS `/tmp` is itself a symlink to `/private/tmp`, so only the
resolved spelling keeps the default usable there. An explicitly configured
`workspace_dir` is never symlink-resolved; a symlink component in it fails
closed.

Only non-secret invoker settings are persisted. Ambient process environment
variables are applied at launch and are not copied into run state.

## Run commands in Google Cloud Batch

Make a `GcpBatchInvoker` the session default — or pass it explicitly to
any `run`/`submit` call, or capture it on a spec with `with_invoker` — to
execute every planned step as one Google Cloud Batch job. The Google client
ships as part of a normal `empiroar-workflows` installation.

```python
from empiroar.core import GwasConfig
from empiroar.workflows import GcpBatchInvoker, JsonRunStateBackend, get_session_context
from empiroar.workflows.invokers.gcp.batch import GoogleBatchOverrides
from empiroar.workflows.tools.gwas.gwas import GwasBatching

config = GwasConfig(
    genetic_data="gs://study-data/genotypes.roar",
    phenotype_data="gs://study-data/phenotypes.parquet",
    output="gs://analysis-results/gwas/run-42",
    sample_set={"all": "gs://study-data/all.samples"},
    phenotypes=["height"],
    target_chromosomes=["chr1", "chr2"],
    write_mode="error-if-exists",
)

invoker = GcpBatchInvoker(
    region="us-central1",
    machine_type="n2-standard-8",
    disk_type="pd-balanced",
    disk_size_gb=100,
    provisioning_model="SPOT",
    overrides=GoogleBatchOverrides(
        project_id="analysis-project",
        docker_image=(
            "us-central1-docker.pkg.dev/analysis-project/empiroar-repo/"
            "empiroar@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        ),
        service_account="empiroar-batch@analysis-project.iam.gserviceaccount.com",
    ),
)

run = get_session_context(
    state_backend=JsonRunStateBackend("/var/lib/empiroar/runs"),
).tools.gwas.run(
    GwasBatching(
        sample_sets_per_batch=1,
        phenotypes_per_batch=1,
        chroms_per_batch=1,
    ).split(config),
    invoker=invoker,
    max_concurrency=2,
)

for step in run.steps:
    print(step.step_key, step.status.value, step.backend_id)
    print(step.stdout_location)
```

For an All of Us submission, replace the explicit `service_account` override
with `job_profile="all-of-us"`. This applies gc-batch's built-in network,
subnetwork, private-address, `us-central1` placement, and active-gcloud-account
settings. Profile values take precedence over the corresponding individual
constructor options, matching `gc-batch create --job-profile all-of-us`.

This plans one job for each selected chromosome and permits both jobs to be
queued or running concurrently. Each step's full Google Batch resource name is
persisted as `backend_id`; `stdout_location` and `stderr_location` point to
the corresponding Cloud Logging views (or the configured `logs_bucket` prefix).

### Instance pool, SPOT ranking, and GWAS phenotype sizing

`machine_type` is either a machine-type string or a `GcpBatchPlacement` pool.
There is no separate placement constructor argument. `placement_grace_seconds`
stays top-level on `GcpBatchInvoker` (default 600; zero is rejected). A string
`machine_type` is a single submit to one machine. A pool ranks machines per submit:
the default weighted ranker draws the first member by `weight` and keeps the
rest in configured order; after `RESOURCE_POOL_EXHAUSTED` has been seen for
the grace window, the walk cancels that attempt and submits the next ranked
machine with the same command.

SPOT ranking is opt-in on the placement object
(`use_spot_placement_score=True`, `spot_placement_algorithm="max"` or
`"spread"`) and requires `provisioning_model` `SPOT` or `PREEMPTIBLE` and a
pool of two to five members. It orders the walk by Compute Engine
`regionAdvice.capacity`. An advice-API failure submits nothing.

GWAS is the only command rewriter. WGR and convert walk the pool with the
planned argv unchanged. For GWAS, `GwasBatching(fit_batch_to_instance=True)`
sizes phenotype batches at plan time — one tier-sized chunk per requested
chromosome at the `min_fallback_vcpus` tier, using the published GRCh38
modifier table — and emits the overflow as additional steps, so every
persisted step carries a complete phenotype list and the requested
sample-set/phenotype/chromosome combinations occur exactly once in the
plan. `GwasPhenotypeStrategy` then rewrites only `--threads` and the
`gc_batch/machine_type=` tag/env from the drawn C4 sibling before submit;
the full planned `--phenotypes` list runs on whatever machine lands. A walk
member whose sized capacity cannot fit a step's complete list is skipped,
a below-floor draw that cannot fit is skipped with a warning and the walk
continues from the floor tier, a step no same-variant member can carry is a
configuration error, as is a non-C4 draw when this policy is on.

Sizing at the floor is a step-count/utilization tradeoff. Because the
machine capacity gate never decreases as vCPUs increase, every sibling at
or above the floor fits the plan chunk, but a floor below the pool's
smallest machine submits needlessly small chunks to larger machines. Set
`min_fallback_vcpus` to the smallest machine you expect to accept
placements — in the example pool below that is the 16-vCPU member — and
expect the plan to grow with the number of phenotype-chromosome pairs
(the example's two-machine pool also walks the C4 variant, so keep the
pool within one C4 variant when this policy is on).

```python
from empiroar.workflows.invokers.gcp.batch import GcpBatchPlacement, GoogleBatchOverrides
from empiroar.workflows.invokers.gcp.instance_selector import InstanceChoice

invoker = GcpBatchInvoker(
    region="us-central1",
    machine_type=GcpBatchPlacement(
        instance_selector=(
            InstanceChoice(machine_type="c4-highcpu-32", weight=3),
            InstanceChoice(machine_type="c4-highcpu-16", weight=1),
        ),
        use_spot_placement_score=True,
        spot_placement_algorithm="max",
    ),
    placement_grace_seconds=600,
    provisioning_model="SPOT",
    disk_type="pd-balanced",
    overrides=GoogleBatchOverrides(
        project_id="analysis-project",
        docker_image="empirico/empiroar@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    ),
)

steps = GwasBatching(
    sample_sets_per_batch=1,
    chroms_per_batch=1,
    fit_batch_to_instance=True,
    phenotypes_per_core=1,
    # The floor is the smallest pool member (the 16-vCPU C4), so chunks
    # are sized for the machine that can fit the fewest phenotypes; a
    # floor below it over-splits the plan (smaller chunks, more steps)
    # and under-uses the larger members when they land, while a floor
    # above a member makes that member's draws get skipped (the planned
    # chunk exceeds its capacity).
    min_fallback_vcpus=16,
).split(config)
```

When `fit_batch_to_instance` is on, `split` requires
`min_phenotype_batch_size <= phenotypes_per_core * min_fallback_vcpus`.
If planning raises an `InvalidConfigurationError` for this condition, lower
`min_phenotype_batch_size` or raise `min_fallback_vcpus`.

### Google Cloud prerequisites

Before submitting, verify every item:

- **Python support.** `empiroar-workflows` requires Python 3.11 or newer,
  matching the Google SDK, logging, protobuf, and Pydantic
  dependency range. There is no separate installation step for the Batch
  backend.
- **Credentials and IAM.** Application Default Credentials (ADC) for the
  calling principal need `batch.jobs.create`, `batch.jobs.get`, and
  `batch.jobs.delete` in the project. Cancellation uses the Batch API's
  cancel operation, whose IAM permission is `batch.jobs.delete`. The
  predefined Batch Job Editor role
  (`roles/batch.jobsEditor`) supplies these job permissions. The principal
  also needs `iam.serviceAccounts.actAs` on the configured runtime service
  account, typically through Service Account User
  (`roles/iam.serviceAccountUser`). The Batch client resolves ADC on first
  submit. When the project override is omitted, project discovery uses ADC
  during invoker construction; a profile-selected gcloud account is also
  resolved during construction.
- **Project and location.** The targeted Google project, supplied through
  the `project_id` override on `GoogleBatchOverrides` (resolved from the
  ambient Google Cloud configuration during construction when omitted),
  and one Batch location such as
  `us-central1`, supplied through the invoker's `region`
  option (explicitly, via the job profile, or from the gcloud
  configuration).
- **Placement names.** Optional `regions` and `zones` entries are unqualified
  names such as `us-central1` and `us-central1-a`. Do not pass
  `regions/us-central1` or `zones/us-central1-a`.
- **Immutable image.** A container image in a registry the Batch VM can pull
  (for example Artifact Registry) that contains the empiROAR executable at
  the configured `executable` path (`/usr/local/bin/empiroar` by
  default). Always pin a digest (`@sha256:` followed by 64 lowercase hex
  characters); movable tags like `latest` and malformed digest references
  change or obscure behavior between planning and execution. The protected
  smoke test refuses to resolve ADC unless this exact digest form is used.
- **Service account.** A dedicated least-privilege service account for the
  VM identity (e.g. Cloud Storage read for inputs and write for outputs and
  logs, and nothing else). Granting application secrets to the VM via the
  service account is the supported secret path until a secret-reference API
  exists.
- **Cloud-accessible inputs and outputs.** The tool configuration's input and
  result paths must already be readable/writable from the Batch VM (GCS URIs
  empiROAR supports directly, or bucket-backed mounts the image provides).
  The workflow performs no uploads, no staging, and no path rewriting.

### Local state, remote execution

The configured state backend's root stays local to the submitting process and
must remain available for the entire synchronous `run`. It is the only
durable run state. If a remote job is still running after an interruption or
a cancellation timeout, check it in the Google console using the persisted
`backend_id`.

### Logs

With Cloud Logging (the default), each terminal step records two Google
console URLs in `stdout_location` and `stderr_location` — views into the
logging console filtered to the job, not byte streams and not local files.
With `logs_bucket` configured, both locations become the
`gs://<bucket>/<short-job-name>/` prefix the Batch agent writes to. Remote
steps never invent a local log path under the state root.

### Environment variables and secrets

The static `environment` mapping is persisted in run state by design, so it
must never contain secrets. `INPUT_DIR` and
`OUTPUT_DIR` are injected into every container by the Batch agent (from
`gc-batch`) with no safe override contract, so setting them is rejected at
construction. Put credentials in machine or service-account identity
instead.

### Interruption with Batch

While local steps escalate to forced process-group termination, Google Batch
has no stronger kill operation than a cancellation request. On the first
`Ctrl-C`, the coordinator requests cancellation for each active job and waits
— sequentially — for terminal evidence, so interrupting a run with `N` active
jobs can take up to about `N * cancellation_timeout_seconds` (default 300).
A second `Ctrl-C` re-requests cancellation for remaining jobs but does not
change remote semantics. A job whose terminal state cannot be established in
time is recorded `unknown` with its `backend_id`; inspect and, if needed,
cancel it in the Google console.

## Interrupt behavior

The two execution modes react to `Ctrl-C` differently.

**Synchronous `run`.** On macOS and Linux, each child runs in its own
POSIX session. The first `Ctrl-C` gracefully terminates owned process groups
and records unsubmitted steps as cancelled. A second `Ctrl-C` forces
termination. Direct children are always reaped before `run` returns or
raises.

**Background `submit`.** `KeyboardInterrupt` during
`poll_for_completion()` (or any other wait) interrupts **only that wait** and
propagates from the waiting call; the non-daemon coordinator thread is
unaffected and keeps executing, and no step is cancelled or mutated by the
interrupt. To stop a submitted run, use `run.cancel()` — the cooperative
request in [Cancel a run](#cancel-a-run): it persists a durable request on
the state backend and wakes the coordinator thread, which shuts the run down
through the same graceful/forced path a synchronous interrupt uses. A
`KeyboardInterrupt` that escapes to the
coordinator thread's wrapper is recorded on the run's private completion
observer like any other `BaseException` and is re-raised by the next
`poll_for_completion()` call (the caller-thread `run` path retains its
existing graceful/forced escalation unchanged).

Google Cloud Batch interruption follows the cancellation-request semantics
described in the Batch section above.

Windows process-tree cleanup is not currently supported.

## Current scope

The package does not provide retries, run reuse, multi-tool
workflows, mixed-type config runs, Delta state, or Rivers execution. A run
accepts one tool's configs into one shared output path; output paths are not
decoupled from configs. Background execution is in-process only: the
non-daemon coordinator makes the current Python process the lifetime
boundary, so there is no daemon, supervisor, detach, reattach,
process-restart survival, and execution is not promised
to survive an abnormal process exit. Cooperative cancellation
(`run.cancel()`, see [Cancel a run](#cancel-a-run)) is the one control
surface: it delivers only through a coordinator that observes the request,
it is not a forced kill, and an orphaned remote job still needs operator
cleanup. Concurrent runs through one session are
supported under the conditions in [Run several workflows
concurrently](#run-several-workflows-concurrently). For Google Cloud Batch it
also does not provide automatic data staging or path rewriting, remote
workflow state, detached monitoring, or parallel remote-job cancellation.
Batched GWAS requires explicit non-empty `sample_set`, `phenotypes`, and
`target_chromosomes` values. Reader-less tools return `None` from
`get_results()`, and Convert export runs have no typed reader (see
[Convert export runs have no typed reader](#convert-export-runs-have-no-typed-reader)).
v1 run-state directories from the earlier single-tool-prototype releases are
not openable by this release.

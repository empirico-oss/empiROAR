# empiroar-workflows architecture

`empiroar-workflows` is an imperative Python layer for planning, executing, and
inspecting batches of native Empiroar tool commands. A caller provides raw
generated tool configs — one config, a homogeneous sequence of them, or the
keyed steps of the GWAS batching facade. The workflow resolves the entire plan,
runs native commands with bounded concurrency, and records every step
transition in a read-only inspectable run typed by the tool's results reader.
Cooperative cancellation crosses the other direction: a durable request
recorded next to the evidence, observed by a live coordinator — the run
views themselves stay read-only projections of recorded evidence.

The current implementation supports every generated tool config through one
generic coordinator — GWAS, WGR, Convert, VariantFilter, Sample, Burden, Meta,
PhenoAssoc, PCA/projection, GRM, KING, LD (report/prune/clump), and
experimental MR — through local subprocesses or Google Cloud Batch jobs
submitted through the `gc-batch` client. Tool-specific knowledge (identity,
output location, CLI tokens, results reader) lives in the generated configs'
own `tool()` descriptors, not in this package. It is a single-tool-per-run
execution layer, not a general workflow DAG engine: one run accepts one tool's
configs writing one shared output.

See [Usage examples](usage.md) for complete Python examples.

## User flow

```mermaid
flowchart LR
  Session["SessionContext<br/>get_session_context() | direct construction"]
  Registry["ctx.tools: closed ToolRegistry<br/>gwas, convert, wgr, ..."]
  Handle["ToolHandle run() / submit()<br/>or ToolRunSpec run() / submit()"]
  Input["Raw config | Sequence[config | spec] | Steps (facade split or lone batched spec)"] --> Handle
  ConfigsTool["type(config).tool()<br/>name / output / to_cli_tokens / reader"] --> Handle
  Session --> Registry
  Registry --> Handle
  Backend["RunStateBackend:<br>JsonRunStateBackend | InMemoryRunStateBackend"] --> Session
  Handle --> Coordinator["Internal coordinator (executors.py,<br/>one fresh instance per run/submit call)"]
  Coordinator --> Plan["Immutable ToolExecutionPlan (run-state schema v3)"]
  Plan --> Backend
  Backend --> State["<state_dir>/<run_id>:<br>run.json, steps/, .tmp/"]
  State --> Run["ToolRun[R] / StepRun"]
  Coordinator --> Invoker["SubprocessInvoker | GcpBatchInvoker"]
  Invoker --> Native["empiroar CLI processes | one Batch job per step"]
  Invoker --> Workspace["SubprocessInvoker only:<br><workspace_dir>/<run_id>/<encoded-step-key><br>stdout.log, stderr.log"]
  Native --> Output["One shared output root per run"]
  Output --> Results["Tool reader: GwasResults | WgrResults | RoarDataset | ... | None"]
  Run --> Results
  Session --> Lookup["Session lookup and listing:<br/>get_run(run_id[, tool]) | get_runs() -> RunGroup<br/>(read-only views carrying the cancel request)"]
  Lookup --> Run
  Lookup --> Group["RunGroup[R]: immutable discovery snapshot<br/>for_tool / filter / get / refresh"]
  Group --> Run
```

The normal entry point is `get_session_context()` — one session-scoped
`SessionContext` over a durable run-state backend. The factory caches one
context per backend *value* (backend equality and hash), so two separately
constructed but equal `JsonRunStateBackend` values share one context — and
therefore one invoker-defaults snapshot; a direct
`SessionContext(state_backend=...)` construction always creates an isolated
context, which is how in-memory state is used. The session's `tools` registry
holds one `ToolHandle` per generated tool (`ctx.tools.gwas`,
`ctx.tools.convert`, …, hyphenated identities spelled with underscores); a
handle creates frozen `ToolRunSpec` values through the real generated config
constructor, and both handles and specs expose `run`/`submit`.
`run(steps, ...)` executes synchronously: the call returns a `ToolRun` only
after all steps are terminal or interrupt cleanup completes. `submit(steps,
...)` performs the same complete preparation in the caller, then moves
coordination onto one dedicated non-daemon coordinator thread, returning an
inspectable run immediately. Both entry points share one preparation stage
and one coordinator implementation:

```mermaid
flowchart LR
  Input["Raw config | Sequence[config | spec] | Steps"] --> Prep["Synchronous preparation:<br>session-bridge input checks,<br>invoker resolution, plan, validation,<br>backend reservation, repository init,<br>context/recorder"]
  Prep -->|"run"| Caller["_coordinate(...)<br>in the caller thread"]
  Prep -->|"submit"| Thread["_coordinate(...)<br>on one dedicated<br>non-daemon thread"]
  Caller --> Invoker["SubprocessInvoker | GcpBatchInvoker"]
  Thread --> Invoker
  Invoker --> Native["empiroar CLI processes | one Batch job per step"]
  Native --> Output["One shared output root per run"]
  Backend["RunStateBackend (owned by the session)"] --> State["Run state: JSON or in-memory"]
  Prep --> State
  State --> Run["ToolRun[R] / StepRun"]
  Caller --> Run
  Thread --> Run
  Output --> Results["Tool reader: GwasResults | WgrResults | RoarDataset | ... | None"]
  Run --> Results
```

**Why the session is not the coordinator.** `SessionContext` owns composition
and policy only — the backend, the context-cache identity, the invoker-defaults
snapshot, and the closed tool registry — and deliberately no scheduling: every
`run`/`submit` call builds one fresh internal coordinator (in
`executors.py`) over the
resolved invoker and backend. That split preserves the proven coordinator's
preflight, polling, failure, and interrupt behavior unchanged; keeps each
coordinator's invoker immutable (a reusable session-owned coordinator would
race concurrent calls that resolve different invokers, and its preparation
lock would serialize unrelated runs); and makes each call's defaults
resolution independent of every other call. The safety of concurrency comes
from atomic backend reservation, fresh run IDs, and the session's own
copy-on-write defaults snapshot — not from a shared coordinator.

While a run is active, another process inspects the same run through the
session reconstructed over the same state root: the typed lookup
`ctx.get_run(run_id, tool=...)`, the untyped lookup `ctx.get_run(run_id)`
whose recorded tool identity selects the reader, or the listing snapshot
`ctx.get_runs()`.

## Interface map

| Interface | Purpose | Current implementation | Typical audience |
|---|---|---|---|
| `get_session_context()` | Compose (and cache) the session for one durable backend | Factory over a private per-backend context cache: `None` means the default `JsonRunStateBackend`; equal backend values share one context and its invoker defaults for the process lifetime | Most callers |
| `SessionContext` | One session-scoped execution surface | Session (in `session.py`): structurally validates and owns the state backend, holds the thread-safe invoker-defaults snapshot, exposes the closed `tools` registry and typed `get_run`, and builds one internal coordinator per `run`/`submit` call | All callers |
| `ctx.tools` / `ToolRegistry` | One handle per generated tool | Closed registry (in `tools/registry.py`) of plain `ToolHandle` attributes built explicitly from the real generated config classes; no registration or mutation API | All callers |
| `ToolHandle` | Create and execute runs for one tool | `ctx.tools.<tool>(...)` returns a frozen `ToolRunSpec` carrying the generated constructor's own `ParamSpec`; `run`/`submit` accept a raw config, spec, `Steps`, or mixed sequence of one tool; per-tool default invoker; typed selector for `get_run` | All callers |
| `BatchableToolHandle` | Create and execute runs for the one batchable tool | The GWAS registry attribute (`ctx.tools.gwas`): identical to `ToolHandle` except calling it returns a `BatchableToolRunSpec` carrying the real `GwasBatching` model class, enabling the fluent `(...).batched(...)` chain; every other registry attribute stays a plain `ToolHandle` | Callers running batched GWAS |
| `ToolRunSpec` | One immutable executable run specification | Frozen value (in `specs.py`): complete config, exact tool, snapshotted backend, and the invoker captured at creation; `with_invoker` copy and side-effect-free `planned_steps()` | Callers composing runs ahead of execution |
| `BatchableToolRunSpec` | One immutable run specification of the batchable tool | Frozen `ToolRunSpec` subclass (in `specs.py`) additionally carrying the batching model class and optional validated options: `.batched(...)` validates through the model's own constructor and replaces whole options on a new value, and `planned_steps()` delegates to the model's `split`; without options it behaves exactly like the base spec | Callers running batched GWAS |
| `SessionContext.get_run()` | Typed read-only run lookup | Validates the ID, loads a read-only execution context through the session backend's reader, checks the recorded `tool_name` against the supplied handle's tool, and returns `ToolRun[R]` with that tool's reader, the cooperative cancellation request method, and no completion observer; without a selector the recorded identity selects the reader (`ToolRun[Any]`, unknown tools raise only from `get_results`) | Monitoring and cross-process callers |
| `SessionContext.get_runs()` / `RunGroup` | List the runs published on one backend | Backend-driven discovery: `list_run_ids()` plus one load per ID, returning one eager immutable `RunGroup` sequence in the backend's own deliberately unsorted order; cached-snapshot `for_tool`/`filter`, `get` by run ID, and membership-preserving `refresh`; corrupt published runs are skipped with one `RuntimeWarning` | Monitoring and cross-process callers |
| `GwasBatching` | Split explicit GWAS selections into disjoint work | Config-to-`Steps` facade: `GwasBatching(...).split(config)` returns keyed `Steps[GwasConfig]` handed straight to a tool handle's `run`/`submit` — there is no executor batching keyword; the fluent `.batched(...)` chain delegates to this same validated split | Callers running batched GWAS |
| `Steps` | Immutable keyed step collection | Ordered configs paired one-to-one with run-unique step keys plus an owned JSON-compatible provenance mapping; raw input enters through `Steps.from_raw` (index keys, `{}` provenance), the GWAS facade constructs it directly with its own keys | Facade authors and package extenders |
| `Tool` / `ToolConfig` | Declare one tool's surface | Generated by `xtask` and shipped with the native extension: `Config.tool()` returns the tool descriptor (`name`, `config_type`, `output_path(config)`); the stub-only `ToolConfig[R]` protocol describes the execution input contract | Generated surface, consumed not implemented |
| `open_results` | Open the typed reader a tool's run feeds | Closed name-to-reader table in `empiroar.results`: the four roar-writing tools map to `RoarDataset`, LD pruning maps to `LdPruneResults`, and KING, PCA, projection, and GRM map to `None`. Everything else maps to its own reader class. `PcaResults`, `PcaProjectResults`, and `GrmResults` exist but are not in this table | Readers and the workflow run views |
| `SubprocessInvoker` | Run and cancel native commands locally | Local `subprocess.Popen` backend that reserves one step workspace per invocation under an independently configured `workspace_dir`, with logs and POSIX process-group cleanup | Callers needing an explicit binary, grace period, or workspace root |
| `GcpBatchInvoker` | Run and cancel native commands in Google Cloud Batch | One one-task Batch job per step through the `gc-batch` client, with an optional weighted or SPOT-ranked machine pool and a poll-driven placement walk; `machine_type` is a string or `GcpBatchPlacement`; re-exported lazily from the package root so importing the root loads no Google SDK module | Callers executing in the cloud |
| `GwasPhenotypeStrategy` | Rewrite GWAS `--threads` and the machine-type tag/env for the C4 machine that will run the step | The only command rewriter. When `GwasBatching.fit_batch_to_instance` is on, the handle returns this strategy; it draws the first ranked C4 machine, walks same-variant core counts, carries the planned `--phenotypes` list verbatim on every candidate, skips members whose sized capacity cannot fit the step's complete list (a below-floor draw is skipped with a warning and the floor-tier walk continues), and fails loudly when no member can carry a step instead of truncating. WGR and convert stay on `DefaultPoolStrategy` | Callers running batched GWAS on Google Batch |
| `RunStateBackend` | Reserve, publish, and list run state | Session-owned reusable protocol: `initialize(plan)` reserves the generated run ID and returns one fresh run-scoped repository; `get_reader(run_id)` returns read-only access for one published run; `list_run_ids()` returns the published run IDs in backend-native (deliberately unsorted) order, omitting empty and partial reservations; `request_cancel(run_id, force=...)` durably records one cancellation request and `get_cancel_request(run_id)` reads it back cheaply — the control record a coordinator polls every pass | Callers configuring persistence and storage extenders |
| `JsonRunStateBackend` | Durable JSON state under one local root | Atomic reservation of `<state_dir>/<run_id>` plus the existing JSON repository durability rules; the default when no backend is passed | Most callers |
| `InMemoryRunStateBackend` | Process-local, path-free state | Locked reservation registry and reader facades; no filesystem effect, no cross-instance visibility, no eviction | Tests and process-local callers |
| `ToolRun` | Inspect a whole active or terminal run | Cached immutable projection backed by a read-only `ToolExecutionContext`, with `refresh()`, `get_status()`, `poll_for_completion()`, `get_results()`, and the one narrow control method `cancel()` (a durable cooperative request that never mutates recorded evidence); obtained from `run`/`submit`, session lookups, or `RunGroup` listing — there is no path-based constructor | Callers and monitoring processes |
| Internal coordinator (`executors.py`) | Run any tool's configs as one scheduled run | Tool-agnostic coordinator: one fresh instance per `run`/`submit` call over the resolved invoker and backend; validates the input, builds one v2 plan with one shared output, schedules bounded commands synchronously (`run`) or on one in-process background thread (`submit`), and returns `ToolRun[R]` with `R` solved from the input configs' `tool()` descriptor. Internal — reached only through the session, handle, and spec surfaces, never constructed by callers | Internal |
| `StepRun` | Inspect one planned command and its evidence | Read-only projection in deterministic plan order | Callers diagnosing individual steps |
| `GwasResults` / `WgrResults` / `RoarDataset` / ... | Read available tool output | Existing `empiroar.results` readers (`GwasResults.from_path()`, `WgrResults.from_path()`, `RoarDataset.from_path()`, ...), selected per tool by `open_results` | Callers consuming results |
| `Invoker` | Supply another execution backend | Backend-neutral protocol; subprocess and Google Cloud Batch are implemented | Backend extenders |
| `RunStateRepository` | Supply one run's mutable storage | Protocol with in-memory and local JSON implementations; constructed per run by the backend, split into recorder (write) and reader (read) capabilities | Storage extenders and tests |

The session surface is imported from the package root — the one sanctioned
re-export, an explicit product requirement:

```python
from empiroar.workflows import (
    GcpBatchInvoker,  # lazy: loads gc-batch/Google SDK on first access
    InMemoryRunStateBackend,
    JsonRunStateBackend,
    SessionContext,
    ToolRunSpec,
    get_session_context,
)
from empiroar.workflows.batching import Steps
from empiroar.workflows.invokers.local.subprocess import SubprocessInvoker
from empiroar.workflows.runs import ToolRun
from empiroar.workflows.tools.gwas.gwas import GwasBatching
```

Every other symbol is imported from its concrete module, and no module defines
`__all__`. The internal coordinator in `executors.py` is likewise not part of
the public surface: callers execute through the session, handle, and spec
entry points above.

## Generic execution

### `SessionContext` and `get_session_context()`

`get_session_context(state_backend=None, *, invoker=None)` is the composition
root for durable sessions. A private module-level cache (`_SessionCache` in `session.py`) holds
one `SessionContext` per backend value under one lock, exposing only a single
atomic get-or-create step: two separately constructed but equal
`JsonRunStateBackend(state_dir=...)` values resolve to one cached context —
and therefore one invoker-defaults snapshot — while a direct
`SessionContext(state_backend=...)` construction always creates an isolated
context. The cache holds strong references for the process lifetime, which is
exactly the sharing contract durable backends want (their equality means
"same storage location") and exactly why in-memory backends are never passed
to the factory: an `InMemoryRunStateBackend` is each instance's own isolated
store, and a process-lifetime cache entry would keep its run state alive
forever. The factory validates the backend surface, rejects in-memory backends,
and checks hashability up front; either rejection raises a clear `TypeError`
recommending direct construction. A non-`None` `invoker` is applied with
`set_default_invoker` on the cached context after lookup (so it replaces the
session default for every holder of that context); `None` leaves the existing
default untouched rather than clearing it.

The session is not the coordinator. It owns composition and policy only: the
backend, the tool registry, and one immutable `_InvokerDefaults` snapshot
replaced under a lock (setters copy-and-swap; every getter, spec creation, and
handle execution reads exactly one snapshot). Each `run`/`submit` call builds
one fresh internal coordinator over the resolved invoker and
backend, which keeps the proven scheduling behavior, makes each coordinator's
invoker immutable, and avoids serializing preparation across unrelated calls —
backend reservations are independently atomic and locked, plans use fresh run
IDs, and defaults have their own snapshot lock.

### Tool handles and run specs

`ctx.tools` is a closed registry (in `tools/registry.py`): one plain,
non-callable `ToolHandle` attribute per generated tool, built explicitly from
each tool's real generated config class and its `Config.tool()` descriptor —
never from mirrored signatures or code generation — with clap hyphens mapped
to Python underscores (`pca-project` -> `pca_project`,
`variant-filter` -> `variant_filter`). There is no registration, mutation, or
lookup API; the registry test compares its handle set against the closed
results-reader table, so a new generated tool without a handle fails that test
rather than shipping silently.

`ctx.tools.<tool>(...)` accepts exactly the generated constructor's own
positional and keyword arguments (the handle carries the constructor's
`ParamSpec`) and returns one frozen `ToolRunSpec`: the complete config, the
exact tool, the session's state backend, and the invoker resolved at creation
(a `with_invoker(...)` value, the tool default, or the session default
current then — or `None` when nothing was set). For the one batchable tool,
`ctx.tools.gwas(...)` returns the `BatchableToolRunSpec` subclass,
which additionally carries the `GwasBatching` model class and behaves
exactly like the base spec until `.batched(...)`. A spec deliberately holds
no session reference. Direct spec execution therefore uses the local
fallback when that snapshot is `None`, regardless of later defaults. In
contrast, a handle-level execution treats the spec's `None` as no
contributed invoker and continues through the handle's current tool and
session defaults. This is a deliberate difference: it preserves a portable
frozen spec while allowing one handle call, including mixed raw/spec
input, to resolve one current default. `spec.planned_steps()` derives the
`Steps` collection the spec executes as, with no state reservation,
command construction, or submission: one single-step positional plan for an
unbatched spec, or the stored batching options' own validated split for a
batched one.

### Spec serialization: strict versioned JSON documents

`ToolRunSpec.to_dict()` emits one strict, newly owned JSON document —
`{"schema_version": 1, "tool_name", "config", "batching", "invoker",
"state_backend"}` — validated with the plan-level `is_json` gate so it
always survives `json.dumps`. The document version is deliberately
independent of the run-state schema (currently run-state version 3): it
describes a specification before any run exists. JSON rather than pickle
because a document is portable, inspectable, and safe to decode — decoding
executes no code.

Every decoder is closed, and the closed boundaries are the design:

- **Tool**: `tool_name` resolves only through the registry module's
  private `_DECODE_BINDINGS` table (built from the same generated classes
  as the handles) — never through a dynamic import, plugin discovery, or
  a recorded class name. An unknown identity is rejected listing the
  generated tools.
- **Config**: rebuilt through the resolved tool's own `config_type`
  constructor, so the generated class itself validates the recorded
  fields.
- **Batching**: only `{"type": "GwasBatching", "options": <model dump>}`
  decodes, and only for the one batchable tool; the options go back
  through the real `GwasBatching` constructor's validation.
- **Invoker**: a captured built-in invoker records its own
  self-describing config and decodes through the closed
  `invoker_from_config` registry; `None` stays unresolved, so
  no document ever constructs the local fallback or needs a local
  binary.
- **State backend**: only the durable `JsonRunStateBackend` round-trips,
  through its public constructor (which re-normalizes the recorded root);
  the reconstructed backend becomes the spec's snapshotted backend
  directly — decoding never creates or consults a `SessionContext`.

Decoding checks the exact outer and nested key sets and the exact integer
schema version before constructing anything; every rejection happens
during decode, before any state exists or credentials could be consulted.
`from_dict` returns `ToolRunSpec[Any, Any]` because identity comes from
the document; the batchable runtime subtype is reconstructed for the one
batchable tool. On encode, a spec carrying anything a document cannot
represent — an `InMemoryRunStateBackend`, a custom backend, a custom
invoker — raises `TypeError` naming the unsupported concrete type instead
of emitting a document that would silently change meaning on decode.
Paths inside the document (the state root, a recorded local executable
and workspace) are machine-local values recorded verbatim; decode
revalidates rather than translates them, and the subprocess constructor
fails loudly when the recorded executable no longer exists.

### Invoker resolution precedence

Each handle execution resolves exactly one invoker, in this order:

1. the explicit `invoker=` argument;
2. the specs' captured invokers (all specs in one call must carry the same
   object, compared by identity; an explicit argument skips the conflict
   check);
3. the tool default (`ctx.tools.gwas.set_default_invoker(...)`);
4. the session default (`ctx.set_default_invoker(...)`);
5. a `SubprocessInvoker()`, constructed lazily here and only here — at
   execution time, after every input check — so a session is fully usable on
   a machine without the `empiroar` binary and the missing-binary error
   surfaces from the execution call itself.

`None` clears either default level. Handle executions read defaults at call
time; a spec with a `None` snapshot contributes no invoker at level 2. Direct
spec execution has no session to read: its order is explicit argument,
captured invoker, then local fallback. Identity (not equality) defines "the
same invoker", because handles are owned by the invoker instance that created
them.

### The per-call coordinator

Each `run`/`submit` call normalizes its input at the session bridge (a bare
config, spec, `Steps` collection, or non-string sequence of configs and
specs; empty input, wrong-tool specs, wrong exact-type raw configs,
differing snapshotted backends, conflicting spec invokers, and any mixture
around a batched spec are rejected there before any state or submission),
resolves one invoker per the precedence above, and builds one fresh internal
coordinator over that invoker and the execution backend. A spec carrying
validated batching options is the one input not unwrapped to its config:
recognized by its stored options — never by its class, so an unbatched GWAS
spec mixes like any other unbatched spec — a lone batched spec contributes its
options model's whole planned split as the run's `Steps` collection, and
pairing it with any other entry is rejected before any state exists.
`run` dispatches to the coordinator's synchronous caller-thread path and
returns only after completion; `submit` dispatches to its background-thread
path, which prepares synchronously and then starts exactly one dedicated
non-daemon coordinator thread. `max_concurrency`, `print_progress`, and
`dry_run` are forwarded verbatim.

Before creating state or launching a process, the single-use coordinator
resolves and validates the complete plan synchronously:

1. **Tuple-ize the input.** A `Steps` collection passes through with its
   validated keys; a bare config is normalized to a one-element sequence; a
   sequence of configs is taken as-is. (The session bridge has already
   unwrapped any unbatched specs to their configs; a lone batched spec
   arrives here as its already planned `Steps` split.) A string or bytes
   value is rejected rather than exploded into characters. Empty input is
   rejected here — the same boundary that normalizes bare configs, never
   the `Steps` value.
2. **Reject mixed exact types.** Every config must be of one and the same
   generated class; mixed lists fail synchronously even where a type checker
   can only infer a union reader.
3. **Resolve the tool from the config's own class.** `type(first).tool()` is
   the single identity source: the persisted `tool_name`, the step-key prefix,
   the output check, and the results reader all come from that descriptor.
4. **Require one shared output.** Every step's `tool.output_path(config)` must
   equal the first's; a run writes one output root.
5. **Validate settings.** `max_concurrency` (1..128) and the boolean `dry_run`
   are checked before the invoker is read.
6. **Own the step collection.** A facade's `Steps` passes through with its own
   human-readable keys and owned provenance; raw input receives the positional
   index keys `{tool}-{index:05d}` and the empty raw provenance `{}` through
   `Steps.from_raw`.
7. **Build and validate the plan.** Each step's argv is exactly
   `(invoker.executable, *config.to_cli_tokens())` — no per-tool command
   code exists anywhere — and each step owns its complete `tool_config`
   through `to_dict()`. The complete plan is validated before any
   initialization.
8. **Initialize state last.** A dry run bypasses the configured backend
   entirely and assembles an unregistered in-memory repository; a non-dry run
   asks the configured backend to reserve the generated run ID and initialize
   exactly one fresh repository before any submission can happen.

No tool-specific validation is retained as hidden special cases. The retired
GWAS shared-secondary-output restriction and the WGR/Convert singleton
restrictions are gone: every complete config schema is assumed safe for
multi-step runs into one output. A config shape whose output has no typed
reader (a Convert export) executes fine; its `get_results` limitation is
[documented](#read-only-run-inspection) instead of enforced at preflight. A
validation failure creates no state directory and submits nothing.

The workflow does not maintain any per-tool list of config fields. Derived
facade configurations are reconstructed from `GwasConfig.to_dict()`, and
commands are rendered with `to_cli_tokens()`. New generated fields therefore
pass through without a workflow-specific argv formatter.

Coordinators are private and single-use, so they carry no preparation lock:
each call prepares through its own fresh instance. Preparation of one run
therefore never blocks another run's scheduling once its state is initialized;
cross-call safety comes from atomic backend reservations, fresh run IDs, and
the session's immutable defaults snapshot.
The coordinator loop's scheduling algorithm fills
concurrency slots in deterministic plan order, polls each owned handle
about once per second, synchronously persists submitted and terminal
transitions, acquires the running transition only on the first backend
observation of running evidence (queued remote jobs stay `submitted` until
their backend reports running), keeps submitting independent work after
ordinary failures, and cancels and reaps owned handles before raising on any
infrastructure failure — with one addition: each pass merges the run's
local controller signal with the backend's durable cancellation request at
the top of the pass and again after the active poll pass, and an honored
request stops submissions and reuses the interrupt shutdown flow with the
requested force (see [Cooperative cancellation](#cooperative-cancellation)).

Keeping `run` in the caller thread is deliberate, not duplication: its
existing first/second `KeyboardInterrupt` graceful/forced cancellation path
depends on the coordinator receiving interrupts in the caller thread, and a
`submit`+wait implementation would silently change those synchronous
cancellation semantics.

### Concurrent reuse contract

One session composes any number of runs of any generated tool — including
concurrent `run`/`submit` calls, each through its own fresh coordinator —
under three call-by-call ownership rules:

- **Unique run IDs reserved through the state backend.** Each run generates a
  fresh 32-lowercase-hex run ID, and the configured backend reserves that ID
  atomically before publishing anything. The JSON backend reserves
  `<state_dir>/<run_id>` with a single atomic directory creation, so
  independent processes sharing a root agree about the winner; the in-memory
  backend reserves per instance under a lock. An already-reserved or
  published ID raises `FileExistsError` and is never deleted, emptied, or
  reused, so two runs can never share one run's state. A failed
  initialization leaves the JSON reservation on disk (empty or partial)
  rather than risking deletion of potentially committed evidence.
- **Distinct safe scientific output ownership.** No two concurrent runs may
  write the same partition of the same output root. Use distinct output
  roots, or shared-root batched GWAS runs whose
  `(sample_set_id, phenotype_id, chrom)` partitions the batching split
  proves complete and disjoint at preflight. A raw multi-config list into
  one shared output is the caller's scientific call: the coordinator enforces
  only that every step's output path is *the same*, not that concurrent
  writers to one root are safe.
- **Thread-safe invoker concurrency on distinct handles.** Each accepted
  submission returns one handle owned exclusively by that step's coordinator,
  and the `Invoker` contract requires implementations to be thread-safe for
  concurrent lifecycle calls on *distinct* handles. A single handle is never
  driven by two coordinators or two overlapping lifecycle calls: each step's
  queued/submitted/running/terminal series is single-owner. Planning reads of
  `executable` and `to_config()` may overlap any lifecycle call for a distinct
  handle and must also be safe.

Interrupts are call-scoped. A `KeyboardInterrupt` delivered to a synchronous
`run` cancels only the run coordinated in that caller thread; a concurrently
submitted run owned by another thread is untouched, and interrupting a
`poll_for_completion()` wait stops only that wait. For submitted runs the same
one-coordinator-thread guarantee applies per run, not per process: there is
one coordinator thread per submitted run.

## Configuration batching

Batching has one public composition surface per batchable tool and one
internal algorithm layer. The batchable tool is GWAS only; every
other tool's callers pass raw configs or a bare config, and the execution
layer normalizes them. The public surface is the fluent spec chain: the
GWAS registry attribute is a `BatchableToolHandle` whose callable form
returns a `BatchableToolRunSpec` carrying the real `GwasBatching` model
class, and `.batched(...)` validates and stores one options value on a
new frozen spec. The internal layer is `GwasBatching.split` over
`ConfigBatcher`/`Steps`; the public spec *delegates* to it — the
validation, key derivation, and provenance live in exactly one place, with
no copied field schema or second splitter.

### `GwasBatching` (the GWAS batching facade)

`GwasBatching` is the supported GWAS batching policy, reached two ways:
`ctx.tools.gwas(...).batched(...)` attaches the validated options
to a frozen spec (a second call replaces the whole options value; the
original spec is never mutated), and
`GwasBatching(...).split(config)` returns one `Steps[GwasConfig]` handed
directly to a tool handle's `run`/`submit` — there is no
executor-specific batching keyword, and both forms plan the identical
run. It splits three scientifically meaningful axes:

- `sample_set`;
- `phenotypes`;
- `target_chromosomes`.

Batch sizes (`sample_sets_per_batch`, `phenotypes_per_batch`,
`chroms_per_batch`) are configured independently for each axis. `GwasBatching`
is a frozen, strict Pydantic `BaseModel`: every size must be an exact positive
integer (booleans, floats, strings, zero, and negatives are rejected at
construction), fields cannot be mutated after construction, and unknown
fields are rejected instead of silently ignored. Chunks are expanded as a
Cartesian product in axis declaration order. Sample-set IDs are sorted to
produce stable ownership despite the generated Rust mapping's
non-deterministic iteration order; phenotype and chromosome order follow the
generated config.

`fit_batch_to_instance` defaults to false and keeps the scalar
`phenotypes_per_batch`. When it is on, `split` sizes the phenotype axis at
plan time per chromosome — each requested chromosome receives its own
tier-sized chunk at the `min_fallback_vcpus` tier from the published GRCh38
modifier table (published sizing table), and each chromosome group runs through the
generic Cartesian split — so every persisted step carries a complete,
disjoint slice of one chromosome's requested phenotypes that fits the tier,
and the overflow becomes additional steps. `sample_sets_per_batch`,
`phenotypes_per_batch`, and `chroms_per_batch` are ignored (one sample
set, one chromosome per step). `placement_strategy()` returns
`GwasPhenotypeStrategy` instead of `DefaultPoolStrategy`. The strategy
rewrites only `--threads` and the machine-type tag/env from the landed C4
machine: `--phenotypes` is carried verbatim on every candidate, a member
whose sized capacity cannot fit the step's complete list is skipped, a
below-floor draw that cannot fit is skipped with a warning and the walk
continues from the floor tier (capacity never decreases as vCPUs rise, so
the floor-tier members always fit a plan chunk), and a step no member can
carry fails loudly — no requested phenotype is silently dropped. Sizing at
the floor is deliberately conservative: the plan grows (more, smaller
steps) when the floor sits below the pool's working members, so the tier
should match the smallest pool machine. The coordinator never branches on
a tool name or a GWAS field: it asks the handle for a strategy and logs
candidate metadata as opaque `key=value` pairs. `split` also fails at plan
time when `min_phenotype_batch_size > phenotypes_per_core *
min_fallback_vcpus` (the chunk cannot reach the requested minimum at the
tier), naming `min_fallback_vcpus` and the required relation.

The strategy requires explicit, non-empty selections. Implicit "all" selections
and list-file alternatives are rejected because the splitter cannot prove
complete, disjoint partition coverage from them. Running one unchanged step
needs no batching at all: pass the config itself to the handle.

Each batch carries a bounded path-safe step key and a complete derived
`GwasConfig`. Scientific chromosome values are unchanged in the config; only
their representation inside the step key is encoded when necessary. The
facade records how the steps were derived in the returned `Steps` provenance:
`{"strategy": "gwas", "options": <the model's JSON dump>}`.

### `Steps`, `ConfigBatcher`, `BatchAxis`, and `ConfigBatch`

`Steps` (in `batching.py`) is the immutable value both execution paths
converge on: one ordered sequence of configs paired one-to-one with validated
run-unique step keys, plus an owned deeply read-only JSON-compatible
provenance mapping. Raw caller-supplied configs enter through
`Steps.from_raw`, which assigns positional index keys `{tool}-{index:05d}` —
repeated or equal config values are legal raw input, so a key encodes
position, never config content, and keys are never derived from a reversible
config serialization — while a batching facade constructs `Steps` directly so
its own human-readable keys survive. Keys are bounded, path-safe, and unique
within a run; the execution layer rejects empty input at preflight, so
`Steps` itself never guesses whether a single value is one config or a
sequence of fields.

`ConfigBatcher` is the internal generic algorithm host for configuration types
that support a complete dictionary round trip. The GWAS facade's private
`_ChromPhenotypeBatcher` subclass declares the three tool-aware axes; it never
persists settings and adds no validation of its own. The base algorithm checks
each emitted config against its declared chunk and then checks global
complete/disjoint Cartesian coverage. `BatchAxis` and `ConfigBatch` are
immutable values used by that algorithm. The public composition surface is the
batchable handle/spec chain plus `GwasBatching` itself: GWAS callers construct
`ctx.tools.gwas(...).batched(...)` or `GwasBatching(...)`, never these
lower-level types (a directly split `Steps` is still a first-class handle
input, but it arrives from the facade, not from caller key/axis bookkeeping).

## Command invocation

### `SubprocessInvoker`

`SubprocessInvoker` is the only production local backend. It:

- launches an argv list with `shell=False`;
- derives each step's workspace from its own `workspace_dir` root, reserving
  `<workspace_dir>/<run_id>/<encoded-step-key>` exclusively per step
  (sibling steps share only the run-level parent); an existing step
  workspace is a workspace invariant failure (`InternalError`), never an
  overwrite request;
- writes stdout and stderr to separate exclusively created files
  (`stdout.log`/`stderr.log`) inside that owned workspace, retaining both
  empty files even if launch fails;
- starts a new POSIX session on macOS and Linux;
- polls and caches one terminal `InvocationResult`;
- measures backend execution timing around launch: `started_at` is captured
  immediately before the `Popen` call (workspace reservation and exclusive
  log-file creation are done first, so setup cost is excluded from any
  derived duration), and `finished_at` is the time of the first poll that
  detected the exit — a *detection* time, not the exact OS exit instant —
  cached once so later polls cannot move it. A subprocess step's
  `duration_seconds` derives from this pair, so it is the
  launch-to-detection span, not launch-to-exit;
- gracefully terminates an owned process group, then escalates after a bounded
  grace period;
- reaps the direct child before cancellation returns.

The workspace root is normalized at construction, created lazily on first
submit, and independent of any state backend: choosing in-memory versus JSON
state never changes where a subprocess runs or where its logs land.

Ambient environment variables are available to the child at launch but are not
copied into persisted run state. Planned commands carry no environment
overrides, so only the invoker's non-secret configuration is part of the
immutable plan.

A caller normally relies on the lazy local fallback — the last-resolution
invoker a session constructs only when an execution needs it.
Construct one explicitly to select a binary, cancellation grace period, or
workspace root, and make it a session or tool default or pass it to one call:

```python
from empiroar.workflows.invokers.local.subprocess import SubprocessInvoker

invoker = SubprocessInvoker(
    empiroar_binary="/opt/empiroar/bin/empiroar",
    grace_seconds=15.0,
    workspace_dir="/data/gwas-workspaces",
)
```

### `Invoker` and `InvocationHandle`

`Invoker` is the backend-neutral extension protocol. It defines an executable
property, submission, polling, terminal-result retrieval, cancellation, and
serializable configuration. The scheduler never constructs backend-specific
request types. `executable` is the read-only executable the planned commands
run with: `SubprocessInvoker` returns its eagerly resolved local binary, and
`GcpBatchInvoker` returns the configured in-container path. The coordinator
renders every step's argv as the executable string followed by that step
config's own generated `to_cli_tokens()` — no tool code consults
`to_config()` for behavior.

`InvocationHandle` exposes only backend and process identity. Backend-specific
objects remain private to the invoker implementation; the Google job resource
name is persisted as `backend_id` and `process_id` stays `None`.

### `GcpBatchInvoker`

`GcpBatchInvoker` submits exactly one one-task Google Cloud Batch job per
planned step. All coordination stays in the generic coordinator: queued remote
jobs occupy the same bounded concurrency budget as running ones and remain
`submitted` until the backend first reports `running`.

**Machine pool and placement walk.** `machine_type` is `str | GcpBatchPlacement`.
A string names the single configured machine. A `GcpBatchPlacement` is a
weighted pool the walk tries after `RESOURCE_POOL_EXHAUSTED` has been observed
for `placement_grace_seconds` (default 600, top-level on the invoker, zero
rejected). The default ranker is weighted: the first machine is a weight
draw and the rest stay in configured order. `use_spot_placement_score` on
the placement object orders the same pool by Compute Engine
`regionAdvice.capacity` (`spot_placement_algorithm` `max` or `spread`) and
requires `provisioning_model` `SPOT` or `PREEMPTIBLE` and a pool of 2 to 5
members. Advice-API failure submits nothing. Ranking happens per submit;
`rng` and obtainability are not constructor arguments.

The tool handle returns a `PlacementStrategy`. `DefaultPoolStrategy` emits
one record per ranked machine with the planned argv unchanged. GWAS
`fit_batch_to_instance` is the only rewriter (`GwasPhenotypeStrategy`):
it rewrites `--threads` and the machine-type tag/env per C4 sibling,
carries the planned `--phenotypes` list verbatim, skips members whose
sized capacity cannot fit the step's complete list, warns and continues
the floor-tier walk when the below-floor draw cannot fit, and fails
loudly when no member of the walk can carry a step. The
walk receives records whose argv is already final and logs metadata as an
opaque mapping. With every policy off the ranker returns the configured
machine as a one-element order, the default strategy emits one record,
and the walk submits once.

**Module and dependency boundary.** The implementation lives in
`invokers/gcp/batch.py` and is the only workflow-owned module allowed to import
the `empiroar.workflows.gc_batch` package or Google SDK modules; an
architecture guard enforces this. The `gc-batch` client and its bounded
runtime dependencies ship as required dependencies of `empiroar-workflows`;
there is no `[google]` extra. Importing the shared interfaces or the
subprocess backend imports neither the `gc_batch` package nor Google SDK
modules, and the package root re-exports `GcpBatchInvoker` lazily
(`TYPE_CHECKING` plus module `__getattr__`/`__dir__`) so importing the root
does not either.

**Construction and submission.** The constructor validates eagerly (including
the network all-or-none rule and the reserved `INPUT_DIR` and `OUTPUT_DIR`
container keys) and freezes the ambient project and profile-selected account
before persisting config. It creates the Batch client only on first submit;
omitting the project or using a gcloud-backed profile requires the relevant
Google configuration during construction. One step becomes one `JobRequest`
whose argv travels natively — the executable is the container entrypoint and the
remaining tokens are command arguments, never `/bin/bash -c`. With no pool,
`create_job()` is called exactly once. A pool walk may create another job
after abandoning a zone-exhausted attempt. The persisted `backend_id` is the
job that placed.

**Persisted config.** `to_config` / `from_config` are a strict inverse over an
exact field set that includes `instance_selector`, `placement_grace_seconds`,
`use_spot_placement_score`, and `spot_placement_algorithm`. Older
`GcpBatchInvoker` documents that omit those keys fail `from_config` by
design.

**Observed state mapping.** Each uncached `poll()` reads `get_job()` once and
maps the Google state to workflow status:

| Google Batch state | Workflow status | Behavior |
|---|---|---|
| `QUEUED` | `SUBMITTED` | Continue polling. |
| `SCHEDULED` | `SUBMITTED` | Continue polling. |
| `RUNNING` | `RUNNING` | The coordinator records the `running` transition once. |
| `SUCCEEDED` | `SUCCEEDED` | Cache terminal success with `exit_code=0`. |
| `FAILED` | `FAILED` | Cache terminal failure with bounded, sanitized evidence. |
| `CANCELLATION_IN_PROGRESS` | `SUBMITTED` | Continue polling. |
| `CANCELLED` | `CANCELLED` or `UNKNOWN` | `CANCELLED` only for a handle with an accepted cancellation request; otherwise anomalous `UNKNOWN` evidence. |
| `DELETION_IN_PROGRESS` | `SUBMITTED` | Continue polling; deletion is not execution evidence. |
| Unspecified/future state | `SUBMITTED` | Emit one bounded diagnostic and continue polling. |

Terminal results are immutable and cached by identity. Google `NotFound` for a
previously accepted job caches `UNKNOWN` evidence with `GoogleBatchJobNotFound`
while retaining the full backend id; authentication, authorization, quota, and
transport errors propagate as infrastructure failures.

**Logs and timestamps.** With Cloud Logging, stdout and stderr become Google
console URLs (stderr filtered to severity `ERROR`) — views into the logging
console, not readable streams. With `logs_bucket`, both locations become the
`gs://<bucket>/<short-job-name>/` prefix the Batch agent writes to. Remote log
locations never claim a local path under the step directory. The
`backend_updated_at` evidence field carries `job.update_time`, which Google
documents as the last time the job *resource* was updated — it is not an
execution finish time and is never presented or used as one.
`backend_started_at` and `backend_finished_at` stay unset because Batch
exposes no reliable task-level start or finish fields, so Batch step
durations remain unavailable (`duration_seconds is None`). Terminal
**observation** timestamps come from the recorder's clock as usual, so a
job whose `update_time` precedes the locally recorded timeline records
correctly.

**Cancellation limitations.** `cancel()` requests cancellation and then waits
until the job reports `SUCCEEDED`, `FAILED`, or `CANCELLED` — completion races
are preserved — bounded by `cancellation_timeout_seconds` (default 300). A
deadline miss caches `UNKNOWN` with `GoogleBatchCancellationTimeout` and the
full backend id for operator follow-up, never a false `cancelled`. `force=True`
only reissues an already accepted cancellation request — the Batch API
offers no kill operation stronger than that request — so it never promises
forced remote termination. The coordinator cancels active jobs sequentially,
so interrupting a run with `N` active jobs can take up to about
`N * timeout` seconds.

**Persistence.** `to_config()` returns a fresh JSON-compatible mapping of
every public option — no client, model, enum, credential, token, clock, or
ambient environment value. The static `environment` mapping is persisted by
design and must therefore never contain secrets; secret material
belongs in the Batch service-account identity until a dedicated secret API
exists.

## Run state

### Backends own roots; runs own one reserved directory each

The session owns one reusable `RunStateBackend` configured at session
construction. `initialize(plan)` is the only entry point that constructs a
repository: it validates the 32-lowercase-hex run ID (`^[0-9a-f]{32}$`),
reserves that ID, and returns one fresh run-scoped repository whose sole
write capability is split into the recorder. `get_reader(run_id)` returns
nothing but a read-only reader for one published run. `list_run_ids()` is
the discovery operation behind `SessionContext.get_runs()`: it returns the
run IDs published on the backend in its own native order — deliberately not
sorted — reporting only fully published runs. Empty and partial
reservations are silently omitted, and listing never decodes state content,
so published-but-corrupt state stays listed and remains distinguishable from
absence through the reader's fail-closed errors. Two control operations
complete the protocol — `request_cancel(run_id, force=...)` durably records
one cancellation request for a published run and `get_cancel_request(run_id)`
reads that record back without loading or validating the run's full state,
so a coordinator can poll it cheaply every pass. They are control records,
not evidence: they never touch the repository, the recorder, or any
transition. All implementations are
safe for concurrent `initialize()`/`get_reader()`/`list_run_ids()`/
`request_cancel`/`get_cancel_request` calls; a
duplicate or already-reserved ID raises `FileExistsError`, a well-formed but
absent ID raises `FileNotFoundError`, and published-but-corrupt state retains
each reader's fail-closed errors (`RuntimeError`).

### Default JSON state

`JsonRunStateBackend(state_dir=DEFAULT_STATE_DIR)` is the composition default.
`state_dir` is a normalized local **state root**, and every non-dry run owns
exactly one **run-state directory** atomically reserved beneath it:

```text
<state_dir>/                     # state root (shared by one backend's runs)
  <run_id>/                      # one run-state directory, atomically reserved
    run.json
    steps/<encoded-step-key>.json
    cancel.json                  # optional control record (see below)
    .tmp/
```

The atomic creation of `<state_dir>/<run_id>` **is** the reservation point:
an existing directory — empty, partial, or fully published — is never
deleted, emptied, or reused, and a failed initialization leaves the reserved
directory on disk (poisoning that run ID) because cleanup could destroy
evidence whose commit status is uncertain. There is no automatic state
cleanup. `run.json` is published only after all queued step documents are
durable; it acts as the marker for a readable run.

`cancel.json` is **adjacent control metadata, not run state**: it exists only
after some caller records a cancellation request, is never written by the
recorder, and plays no part in publication or listing (discovery keys on
`run.json` alone, so a run with a pending request lists exactly like any
other). The request merges monotonically — the first request stamps the UTC
`requested_at`, a later `force=True` escalates the record while preserving
that timestamp, and a later `force=False` never weakens an escalation; a
repeat that changes nothing rewrites nothing. Concurrent writers race only on
that merge, and the worst outcome is a lost force upgrade the next
`request_cancel(force=True)` corrects. The record uses the same
descriptor-relative, no-follow atomic write and durability sync rules as
every other state document, so a partially written request is never observed.

Listing is marker-driven: `list_run_ids()` scans only the immediate real
directories under the normalized root, validates each candidate name as a
run ID, does not follow symlinks, and returns exactly the
directories carrying a real regular `run.json`. Empty reservations, partial
initialization, stray files, and malformed names are omitted silently; a
state root that does not yet exist lists nothing and is never created. The
scan preserves the filesystem's native iteration order — the caller-facing
contract deliberately promises no ordering.

New runs persist a manifest with `schema_version: 3`. Version 2 dropped the
v1 plan-level `base_tool_config` and `results_kind` fields — each step's owned
`tool_config` already carries its complete config, and tool identity
(`tool_name`) is what readers dispatch on — and replaced the historical
`batcher_config` with a required `provenance` mapping (`{}` for raw inputs,
`{"strategy": ..., "options": ...}` for facade-derived steps). Version 3 adds
the three nullable backend timing evidence fields to every step document
(`backend_started_at`, `backend_finished_at`, `backend_updated_at`, always
present, UTC-encoded) and derives each snapshot's `timestamp_semantics` from
the family version: `"observation"` for v3, `"legacy_mixed"` for v2. The
decoder reads valid v2 **and** v3 run families with per-version exact key
sets and requires manifest and step versions to agree; v2 timestamps and
durations are preserved exactly as stored, with `None` backend evidence —
never inferred from legacy terminal timestamps — and no migration or rewrite.
A v1 run-state directory from the earlier single-tool-prototype releases is
rejected explicitly rather than misread, and older package versions cannot
read v3 state (new runs are fresh writes, never upgrades of historical
directories).

### Observation timestamps and backend timing evidence

Two timestamp meanings are deliberately separated:

- **Workflow observation timestamps** (`queued_at` … `unknown_at`) describe
  when the workflow **recorded** each status, in UTC. A transition's
  observation comes from an explicit `timestamp=` argument or the recorder's
  local clock; backend timing never supplies one. The recorder normalizes
  every proposed observation against the step's latest recorded observation
  (`max(proposed, latest)` — `queued_at` included, so the very first
  transition cannot regress) under the repository's single-writer lock, so a
  backward local wall-clock read still persists a coherent non-decreasing
  timeline; one `observation_timestamp_normalized` warning records the raw
  and effective values. Equal successive timestamps are valid.
- **Backend timing evidence** (`backend_started_at`, `backend_finished_at`,
  `backend_updated_at`) is whatever the invoker supplied, normalized to UTC
  (or omitted as `None` with a `backend_timing_invalid` warning when
  unusable — naive, or not a datetime), and is never compared against the
  observation timeline: it may legitimately precede or follow any workflow
  timestamp. `duration_seconds` derives only from a usable `backend_started_at`
  / `backend_finished_at` pair with a non-negative difference; a reversed
  pair is preserved verbatim with a warning and no duration, and
  `backend_updated_at` never participates in duration.

Subprocess workspaces and logs are **not** part of run state. The repository
layout above contains no `logs/`; each `SubprocessInvoker` reserves step
workspaces independently under its own configured workspace root
(`DEFAULT_WORKSPACE_DIR = /tmp/.empiroar/workflows/subprocess-workspaces`).
The default is stored in symlink-resolved physical form (`/private/tmp/...`
on macOS, where `/tmp` is itself a symlink and the no-follow workspace walk
would otherwise reject it); explicitly configured roots are never
symlink-resolved and fail closed on any symlink component:

```text
<workspace_dir>/                 # workspace root (one per invoker)
  <run_id>/                      # shared run-level parent (sibling steps coexist)
    <encoded-step-key>/          # exclusively reserved step workspace
      stdout.log
      stderr.log
```

The recorded `stdout_location` and `stderr_location` per step are the
authoritative log paths: a state backend choice never changes them, and step
documents record whatever location each backend actually produced — local
files for subprocess steps, Cloud Logging console URLs or a GCS prefix for
Google Batch steps (which never fabricate local paths).

Step updates use same-filesystem temporary files, file flushing and syncing,
atomic replacement, and directory syncing where supported. Reads are anchored
to verified directories and reject symlinks, unexpected files, identity
mismatches, malformed documents, changed plans, and incoherent persisted
timelines — decoding stays fail-closed on a non-decreasing
observation-timeline violation and on non-UTC backend timing encodings,
because the recorder normalizes observations and UTC-normalizes backend
evidence before writing, so such a document signals corruption rather than a
legitimately recorded outcome.

`JsonRunStateReader` reopens one run-state directory without write
capabilities. It loads a complete plan and all expected step documents
before replacing its cached snapshot, so a failed refresh leaves the previous
coherent snapshot available.

### In-memory state

`InMemoryRunStateBackend` keeps state process-local and path-free: no state
directory, no filesystem operation, and no cross-instance visibility — a run
is reachable only through the same backend instance that initialized it. A
private lock serializes the `_initializing` reservation set and the
`_readers` registry of reader facades; a failed initialization releases the
unpublished reservation, and the writable repository is returned only to the
recorder path and never stored in the read registry. Listing snapshots the
`_readers` registry's insertion-order keys under the same lock, so an
in-progress reservation is never listed — matching the JSON backend's
omission of unpublished directories — and the order stays the registry's own,
deliberately unspecified for callers. Runs live for the current process's
lifetime, and automatic eviction is out of scope.

`InMemoryRunStateRepository` implements the same transition contract under
one lock without writing files; its reader facade is separate from the
writable repository and exposes only read methods.

### Repository protocols

`RunStateReader` provides `refresh()`, `snapshot()`, and `get_step()`.
`RunStateRepository` adds initialization and transitions. One repository is
constructed per run by the backend and is bound to exactly one run ID and
plan; the backend protocol above is the injection seam. Normal callers
configure a backend on the session (or accept the JSON default) and never
construct repositories directly.

## Read-only run inspection

### `ToolRun`

`ToolRun` is the user-facing view of a run. It stores one read-only
`ToolExecutionContext` and caches one immutable `RunSnapshot`; all properties
are projected from that same snapshot. Calling `refresh()` asks the context
for one newer coherent snapshot and atomically replaces the cache. The
context encapsulates the backing `RunStateReader` and its
refresh-then-snapshot sequence, so `ToolRun` never calls reader methods or
reaches through the context to obtain its backing capability. One private,
keyword-only cancellation callback may additionally be attached by the
construction site: every public run source — `run`/`submit`, both
`get_run` forms, `get_runs`/`RunGroup` members, and `refresh` results —
attaches one, so `cancel()` (see [Cooperative
cancellation](#cooperative-cancellation)) is available on every run a
caller can hold; directly constructed views omit it.

Every run view is obtained through one of three session-driven read paths,
and none resumes execution:

- `SessionContext.get_run(run_id, tool=handle)` is the typed session lookup:
  it delegates to the module-level `_lookup_run` helper, which validates the
  ID, loads a read-only execution context from the session's configured
  backend, verifies the persisted `tool_name` against the supplied handle's
  tool, and returns the concrete `ToolRun[R]` from that tool's reader binding.
  Lookup never constructs the per-call coordinator or resolves an invoker.
- `SessionContext.get_run(run_id)` is the untyped lookup: the loaded
  context's recorded `tool_name` resolves the reader through the closed
  `tool_by_name` lookup plus the tool-to-reader table behind `open_results`
  — all bound at import time, so persisted state cannot request an
  arbitrary Python import or callable. A gwas run reopens with
  `GwasResults`, a wgr run with `WgrResults`, any of the four roar-writing
  tools with `RoarDataset`, `ld-prune` with `LdPruneResults`, and a tool
  bound to `None` (pca, pca-project, grm, king) reopens with `get_results`
  returning `None`.
  `PcaResults`, `PcaProjectResults`, and `GrmResults` are separate
  metadata readers opened from the output path; they are not this binding.
  An unknown persisted tool name still constructs a
  fully inspectable view; only its results factory raises a clear
  `ValueError` when called. The view is deliberately untyped
  (`ToolRun[Any]`) because the tool identity arrives from persisted run
  state.
- `SessionContext.get_runs()` is the listing path (see `RunGroup` below):
  the backend's `list_run_ids()` plus one untyped load per ID, so the same
  recorded-identity reader resolution drives every member.

All returned views observe state through read-only projections and carry no
completion observer (see below); `cancel()` — a request recorded on the
backend — is the single control method. There is no path-based constructor:
the backend owns the layout, and a monitoring process reconstructs a
session over the same state root.

`get_results()` constructs the results reader for the plan's output root
through the tool's binding. It is not a workflow completion check. Active
and partially failed runs may expose a valid subset of the expected
partitions. One documented limitation: a Convert **export** run
(`to != "roar"`, e.g. `to="plink"`) executes and records like
any other run, but its output is not a ROAR dataset and `RoarDataset` is the
only Convert reader, so `get_results()` raises `ValueError` before attempting
to open that reader. This decision comes from the persisted step configs and
is independent of completion status. Read the export artifacts directly from
`run.output_path` instead.

### `RunGroup`

`RunGroup[R]` (in `runs.py`) is the listing read model: one eager,
immutable `Sequence[ToolRun[R]]` over exactly the run IDs one discovery
observed, in the backend's own discovery order — deliberately unsorted, with
no caller-facing ordering promise. The session builds it by listing the
backend's published run IDs and loading each one exactly like a
selector-less `get_run`; there is no session-local run tracking list, so the
backend state is the sole discovery source.

- `for_tool(str)` returns an untyped `RunGroup[Any]` selected by recorded
  tool name; `for_tool(handle)` compares the handle's tool identity against
  each member's recorded `tool_name` and preserves that handle's results
  type. Selection reads the cached snapshots, never the backing state.
- `filter(status=...)` keeps the members at one aggregate status from their
  cached snapshots and returns a new group of the same element type.
- `get(run_id)` returns the unique member recording that identity or raises
  `KeyError`.
- `refresh()` reloads exactly the group's own run IDs through a retained
  private loader and returns a new group. It observes state written since
  the snapshot — including a run a writing process drove to terminal — but
  never discovers newly published runs (a fresh `get_runs` call does), never
  mutates the original group, and never reorders. A member that became
  corrupt since discovery fails loudly instead of being silently dropped.

Discovery distinguishes absence from corruption: an empty or partial
reservation is silently absent from `list_run_ids()` (it was never a
published run, so no warning is warranted), while a run listed because its
`run.json` marker exists but whose state cannot be opened coherently is
skipped from the group with one `RuntimeWarning` carrying the run ID and
the backend — the run stays on disk and still fails loudly when addressed
directly through `get_run`. Unknown recorded tool names are listed and
inspectable; tools bound to `None` in `open_results` are ordinary members
whose `get_results` yields `None`.

### Monitoring: `get_status()` and `poll_for_completion()`

`ToolRun.get_status()` refreshes exactly once and projects the stable
JSON-compatible status document from that one coherent snapshot:

```python
{
    "run_id": run.run_id,       # string
    "tool_name": run.tool_name,  # string
    "status": run.status.value,  # aggregate run status
    "step_counts": {             # every InvocationStatus, zeros included
        "queued": 0, "submitted": 0, "running": 0,
        "succeeded": 0, "failed": 0, "cancelled": 0, "unknown": 0,
    },
}
```

The `step_counts` mapping always contains all seven `InvocationStatus` values
in enum declaration order with integer counts, including zeros; the document
contains only strings, integers, and nested string-keyed dictionaries and
requires no persisted schema. Projected properties such as `status` and
`steps` remain cached-snapshot views until `refresh()`; `get_status()` and
`poll_for_completion()` refresh before reporting.

`ToolRun.poll_for_completion(*, timeout=None, poll_interval=1.0)` accepts a
finite non-negative `timeout` (or `None`) and a finite positive
`poll_interval`, rejecting booleans, non-numeric or non-finite values before
any observation. It computes one monotonic deadline, refreshes once per pass,
bounds every wait by `min(poll_interval, remaining)`, and returns `self` when
completion conditions hold; a zero timeout performs one immediate observation.
Expiry raises built-in `TimeoutError` without cancelling, completing, or
mutating the run, so waits can be repeated. Caller `KeyboardInterrupt` while
waiting escapes only the wait; the run keeps executing.

### Local completion versus reopened durable-only polling

`ToolRun` has an optional, private, keyword-only `_completion` constructor
argument holding a `concurrent.futures.Future[None]`. Only the background
`submit` path supplies it; session lookups (`get_run`, the members of a
`RunGroup`), and all direct read constructions omit it, and it is never
persisted, never given repository
write capability, and never exposed as a property.

- A **locally submitted** run returns from `poll_for_completion()` only when
  both a freshly refreshed durable snapshot is terminal **and** the future has
  completed successfully. A settled exceptional future is observed before any
  wait (or before returning), re-raising the coordinator's exact
  `BaseException` even when durable steps remain queued or nonterminal. This
  closes two races: terminal step states followed by a coordinator
  infrastructure failure, and a future completing before the final durable
  transition is recorded. The future's retained outcome makes repeated waits
  deterministic.
- A **reopened** run (`ctx.get_run(run_id)`, with or without a tool
  selector, including every `RunGroup` member) carries no completion
  observer: polling is durable-state-only and returns on a terminal
  refreshed snapshot. If the
  writing process dies before recording a terminal state, the reopened run can
  only keep refreshing or time out — it never receives the writer's
  exception, and no read path reconnects to or resumes the coordinator.

Wait wake-up uses the future's timed `result(timeout=...)` for local runs
(swallowing only its timeout as "not settled yet") and `time.sleep()` for
reopened runs; both are bounded by the remaining monotonic deadline.

### `StepRun`

`run.steps` returns immutable `StepRun` projections in plan order. A step
exposes:

- its key, tool, effective config, exact command, and output;
- queued, submitted, running, and terminal UTC observation timestamps and
  the read-only `timestamp_semantics` label (`"observation"` for current-schema
  runs, `"legacy_mixed"` for historical v2 runs whose terminal timestamps may
  be backend times);
- independent backend timing evidence: `backend_started_at` /
  `backend_finished_at` (execution start/finish evidence, UTC-normalized; the
  pair derives `duration_seconds` only when usable and non-negative) and
  `backend_updated_at` (backend resource-update time — Google Batch's
  `job.update_time` — never execution finish and never duration input), each
  `None` when the backend supplied nothing usable;
- backend and process identity;
- exit code or termination signal;
- stdout and stderr locations;
- structured invocation error evidence;
- the log surface: `get_logs`, `follow_logs`, `print_logs`, `display_logs`,
  `download_logs`, `get_log_status` and `with_log_location`, all backed by
  the private per-view log capability described in ["Run-log
  streaming"](#run-log-streaming) and reader contracts from
  `empiroar.results`.

Neither view exposes state transitions: `StepRun` has no methods at all, and
`ToolRun`'s single control method is the cooperative cancellation request
described next.

### Cooperative cancellation

`ToolRun.cancel(force=False)` is a *request* channel beside the evidence
channel — the two never meet inside a view. The method validates `force` as
an exact boolean, refreshes once, and returns immediately for a terminal run
without recording anything (terminal evidence is authoritative: a request
can neither change it nor needs recording). Otherwise it invokes the private
cancellation callback attached at construction, which durably records the
request through `request_cancel` first — the durable record is what a
coordinator in *any* process observes — and then signals a matching live
controller in this process for a prompt wake. It returns as soon as the
request and the local signal are set, without waiting for terminal status
and without ever claiming the run was cancelled; the outcome is learned by
polling (`poll_for_completion`/`get_status`). A view with no cancellation
capability — a `dry_run=True` preview or a directly constructed view —
fails loudly with `InvalidConfigurationError` rather than silently
no-op-ing.

**Live controller registry.** Each coordination registers one process-local
controller in a process-global registry keyed by backend location (the
normalized `state_dir` for durable JSON backends, object identity for
in-memory and custom ones) plus run ID — registered after state
initialization and before any coordination or thread exposure, released in a
`finally` over every outcome, guarded by a lock held only for dict
operations. A registered controller is exactly this process's proof that a
coordinator for that run is live *here*; it owns no executor, recorder,
repository, or handle, so a signal alone can never drive a state transition.

**Control/evidence boundary.** The coordinator — and only the coordinator —
merges the controller's local signal with `get_cancel_request` at the top of
every scheduling pass and again after each active poll pass (the
between-pass wait is wakeable in bounded slices, so a local cancel is
honored promptly; a request written by another process is honored on the
next control poll, about once per second). The durable record's timestamp is
authoritative; a locally signalled `force` escalation the record has not
observed yet is honored immediately. A control-read failure is an
infrastructure error exactly like a poll failure: owned work is cancelled and
reaped before the error raises. A honored request stops submissions first —
the unsubmitted queued suffix is marked cancelled in place — and then reuses
the interrupt shutdown flow with the requested force: active handles go
through the existing graceful/forced cancel-and-record path, and a step is
never marked cancelled before its invoker reports terminal evidence. No
status edge was added, and completion races are preserved: a step that
finishes first keeps its real terminal evidence.

**The orphan ambiguity.** When no controller is registered in this process,
the callback still persists the request and then emits a `RuntimeWarning`:
a live coordinator in another process honors it on its next control poll,
but v1 has no lease, so absence from the local registry cannot prove any
coordinator dead or alive. The warning therefore never means the request
failed to persist, and `cancel` never raises after a successful persist or
claims the remote work was cancelled. If no coordinator observes the
request — the submitting process died — any already-submitted remote work
is orphaned: deferred recovery does not exist in v1, and an operator must
clean up (for Google Batch, using the step's persisted `backend_id`).

**Force is backend-owned.** Locally, `force=True` skips the graceful
`grace_seconds` window and proceeds directly to forced process-group
termination. Google Cloud Batch exposes no kill operation stronger than a
cancellation request, so `force=True` only reissues an already accepted
request — it cannot force remote termination — and the coordinator cancels
active jobs sequentially, so a request affecting a run with `N` active jobs
can take up to about `N * cancellation_timeout_seconds` (default 300) to
settle; a job whose terminal state cannot be established in time is recorded
`unknown` with its full backend id, never a false `cancelled`.

## Run-log streaming

### Identity assignment and validation

Every submitted plan records one durable, unique log identity per step. The
plan derives a workflow run id before step keys exist; a config without an
explicit `run_id` is rebuilt with `{workflow_run_id}-{sha256(step_key)[:16]}`,
and the derived value is what gets persisted in `tool_config` and rendered
into `--run-id` argv. An explicit id is trimmed and preserved verbatim.
Before any state is reserved, the plan validates identities: explicit ids
must be unique across steps, and each explicit id's final log or any part
must not already exist (cloud head + one bounded listing; local `exists`).
The probe is bounded by the reader's request budget and fails closed — a
probe error blocks submission with the cause chained. Generated ids are never
probed.

### Capability injection

Neither the scheduler nor rating has a privileged log path. `_logs.py`'s
private `RunLogAccess` is attached at every `ToolRun` construction site —
executor returns, session lookups, dry runs — exactly like `_cancellation`;
it resolves each step's identity from the persisted config through the same
closed decode registry spec documents use, then asks Rust for the location
(the single `resolve_run_log_location` naming authority). The readers come
from `empiroar.results.run_logs.RunLogReader` over the dedicated bounded logs
store, whose per-attempt timeouts and disabled retries are tightened for
polling without touching any results store.

### The coordinator does no log I/O

`executors.py`'s background coordinator never opens, reads, uploads or
caches logs. Viewers own the polling, the cursors and the deadlines; a log
failure can stall a step's console line but never scheduling, cancellation,
or an execution outcome, and a viewer timeout or interrupt never cancels a
run.

## Status and failure model

Invocation statuses are `queued`, `submitted`, `running`, `succeeded`,
`failed`, `cancelled`, and `unknown`. `ToolRunStatus` derives the aggregate run
state from its steps.

Ordinary outcomes are represented in state rather than raised across the
execution boundary:

- nonzero native exits and unexpected signal deaths produce failed steps;
- coordinator-requested signal termination produces cancelled steps;
- a Google job whose cancellation request was accepted and then observed
  `CANCELLED` produces a cancelled step;
- invoker outcomes without reliable terminal evidence — a Google `NotFound`,
  a cancellation-wait timeout, or an unowned cancellation — produce unknown
  steps that retain the full backend id;
- one ordinary step failure does not prevent independent queued steps from
  running.

A step stays `submitted` until the backend reports `running`, and it may move
directly from `submitted` to a terminal state; the `running` transition is
recorded at most once, from observed evidence only.

Infrastructure failures are different. If invocation monitoring or state
persistence fails after launch, the coordinator cancels and reaps all owned
children before raising. In synchronous `run` the exception propagates in the
caller; in `submit` the coordinator's cleanup raises on the background
thread, the exact exception is recorded on the private completion future and
logged once as ERROR `event="tool_execution_failed"` (run/tool identity,
exception type, and traceback only — never command or config content), and
`poll_for_completion()` re-raises it to the caller. The submitting process's
first interrupt requests graceful cancellation; a second interrupt forces
active cancellation promptly. With the Google backend, cleanup waits for
terminal evidence per job (see `GcpBatchInvoker` above), so interruption
time is bounded by the product of active jobs and the configured cancellation
timeout. For a submitted run a caller interrupt while waiting stops nothing
but the wait — the first/second escalation path exists only for interrupts
the synchronous coordinator itself receives; a submitted run is stopped
through `ToolRun.cancel()`, the cooperative request documented in
[Cooperative cancellation](#cooperative-cancellation).

## Shared domain values

`empiroar.workflows.model` defines the immutable values exchanged by the
layers: `ToolCommand`, `InvocationContext`, `InvocationResult`,
`ToolExecutionPlan`, `PlannedStep`, transitions, snapshots, statuses, and
structured errors.

`InvocationContext` is identity-only: it carries exactly `run_id`, no state or
workspace paths. Each backend derives its own locations from that identity —
`SubprocessInvoker` pairs it with its configured workspace root, and
`GcpBatchInvoker` derives job names and correlation labels — so no backend
can couple state storage to process workspaces.

These values are public for typed extensions and inspection tooling, but normal
callers rarely construct them. The coordinator, the recorder, invoker, and
repository create and validate them as execution progresses.

`ToolExecutionStateRecorder` is the coordinator's internal mutation boundary.
It owns the writable repository privately and exposes the domain methods for
submitted, running, terminal, cancelled, and unknown transitions. The
`create_tool_execution_state(*, plan, state_backend)` factory asks the
configured backend to reserve the plan's run ID and initialize one repository,
then assembles the recorder alongside a peer read-only `ToolExecutionContext`
backed only by the repository's `RunStateReader` facade. Neither capability
owns the other. The context is path-free and reader-derived: it captures the
immutable plan, run identity, tool identity, and cached plan metadata from
that single reader's initialized snapshot — the one authoritative source of
plan data, so a reader can never be paired with a separately supplied plan
for another run — and exposes only snapshot/step reads, no state directory,
no transition methods, and no path back to the writable repository.
Read-only reopening (`load_tool_execution_context` through a backend)
assembles the same reader-only capability for existing runs without
initialization, reservation, or scheduling. Application callers should use
`ToolRun` for inspection instead of constructing these internal execution
capabilities directly.

## Background execution and process lifetime

`submit` is in-process background execution, not a service boundary:

- exactly one dedicated coordinator thread per submitted run, `daemon=False`,
  named `empiroar-{tool_name}-{run_id}-coordinator`; the threading runtime
  itself retains the thread, so `ToolRun` needs no thread reference;
- one coordinator owns exactly the handles of its own run; concurrent runs
  through one session are permitted under the backend-reservation,
  distinct-output-ownership, and distinct-handle invoker rules in
  [Concurrent reuse contract](#concurrent-reuse-contract);
- normal interpreter shutdown waits for the non-daemon coordinator; an
  abnormal exit (crash, `os._exit`, SIGKILL) ends execution with no
  guarantee — the current process **is** the lifetime boundary, and this is
  not persistence of execution;
- no daemon, subprocess monitor, supervisor, `atexit` manager, detach,
  reattach, resume, reconciliation, or run reuse, and no
  `join()`, `wait()`, or thread accessor on `ToolRun`/`StepRun` —
  cancellation is the cooperative `ToolRun.cancel` request ([Cooperative
  cancellation](#cooperative-cancellation)), never a thread-control or
  forced-kill surface;
- a `Thread.start()` failure after repository initialization propagates
  synchronously and abandons the initialized queued state as-is: nothing was
  submitted and nothing is retried, resumed, or cleaned up;
- the atomic JSON state remains the only cross-process observation boundary;
  the completion future is private, optional, and never persisted, restored,
  or recreated by session lookup or listing;
- `_submit_step()` and `_poll_active()` keep their current transition rules:
  background execution is a threading wrapper, not a new backend path.
  Deliberate caller-thread `run` keeps the existing first/second
  `KeyboardInterrupt` cancellation escalation, which depends on the
  coordinator receiving interrupts in the caller thread.

Background execution is independent of backend choice: a submitted run may
coordinate any invoker, and `GcpBatchInvoker` uses the same coordinator,
the existing `InvocationStatus`/`ToolRunStatus` statuses, the same atomic
`RunStateReader` observation boundary, and the same
`get_status()`/`poll_for_completion()` polling APIs. Its submitted-versus-
running lifecycle is described under `GcpBatchInvoker` above.

## Package boundaries

Production imports flow in one direction:

```text
model
  -> execution (invokers.interfaces), state
  -> context, runs
  -> batching
  -> specs, tools.registry
  -> session
  -> executors
  -> tools.gwas
```

```text
batching       -> model only (tool-agnostic; no generated config APIs)
specs          -> generated tool surface (Tool), batching, executors (invoker
                  surface validation only), model (is_json for the document
                  gate), state (JsonRunStateBackend codec), exceptions, and
                  invokers (the closed invoker_from_config decoder plus the
                  eagerly loaded SubprocessInvoker; the Google invoker class
                  imports only inside to_dict); imports session only inside a
                  function (the documented cycle break), and tools.registry's
                  private decode table only inside from_dict (a second cycle
                  break, same pattern)
tools.registry -> generated Empiroar config APIs (every config class), specs,
                  exceptions; imports session only under TYPE_CHECKING (the
                  runtime edge is session -> registry)
session        -> generated Empiroar tool surface (Tool, tool_by_name), executors
                  (one coordinator per call), specs, tools.registry, context,
                  runs, state, invokers.local.subprocess, batching, model
executors      -> generated tool surface read structurally (type(config).tool()),
                  empiroar.core Tool / tool_by_name, empiroar.results open_results,
                  batching, context, runs, state, invokers
tools.gwas     -> generated Empiroar config APIs (GwasConfig), batching, all lower layers
```

The package initializer (`__init__.py`) re-exports the session surface —
`get_session_context`, `SessionContext`, `ToolRunSpec`, `ToolHandle`,
`ToolRegistry`, `JsonRunStateBackend`, `InMemoryRunStateBackend` — as the
documented entry point. That root surface is an explicit product requirement
and the sanctioned exception to the no-re-export rule; no `__all__` is
defined anywhere. `GcpBatchInvoker` is re-exported from the root lazily
(`TYPE_CHECKING` plus module `__getattr__`/`__dir__`, the proven
`invokers` pattern), so importing the root loads neither the `gc_batch`
package nor Google SDK modules.

Inside `invokers`, `interfaces` is the shared backend-neutral layer that
`subprocess` and `batch` build on, and `batch` alone reaches the
`gc_batch` package and the Google SDK. Inside `tools`, `gwas` hosts the GWAS
batching facade and `registry` the closed tool-handle registry;
`tools/__init__.py` is a docstring-only marker with no re-exports. Runtime
imports are module-scoped, and lower layers do not import a concrete tool
module or a package initializer.

The coordinator reads the tool surface structurally — `type(config).tool()`,
`to_cli_tokens()`, `to_dict()` — through the stub-only `ToolConfig` protocol;
it imports no generated config class, and the typed reader dispatch lives
behind `empiroar.results.open_results` (the `results -> core` import
direction is preserved; `results` may depend on `core` at runtime, never the
reverse).

## Current implementation scope

Implemented now:

- the session surface: `get_session_context` factory caching one context per
  durable backend value, direct isolated `SessionContext` construction for
  in-memory state, and thread-safe immutable invoker-defaults snapshots with
  the documented five-level resolution precedence (explicit argument, spec
  invoker, tool default, session default, lazily constructed local
  fallback);
- the closed `tools` registry (in `tools/registry.py`): one plain
  `ToolHandle` per generated tool — the GWAS attribute is the one
  `BatchableToolHandle` — with typed spec creation through the real
  generated config constructor's `ParamSpec`, handle/spec `run`/`submit`,
  and per-tool default invokers;
- frozen `ToolRunSpec` values (in `specs.py`) snapshotting the state backend
  and the resolved default invoker at creation, with `with_invoker` copies
  and side-effect-free `planned_steps()`; the batchable GWAS subclass
  additionally carries the `GwasBatching` model class and optional
  validated options (`.batched(...)`, with whole-value replacement and
  `planned_steps()` delegating to the model's split);
- strict versioned JSON spec serialization (`ToolRunSpec.to_dict()` /
  `from_dict`, schema version 1 — independent of the run-state schema
  version, currently 3): newly
  owned `is_json`-validated documents, exact outer/nested key-set and
  integer-version decoding, closed tool/invoker/batching/backend decoders
  with no dynamic imports or credential resolution, credential-free
  Google decode and executable revalidation for the local invoker, and
  `TypeError` on encode for unsupported concrete invoker or backend types;
- typed and untyped session run lookup (`SessionContext.get_run`), with typed
  selectors delegated to the read-only module-level `_lookup_run` helper,
  plus backend-driven run listing (`SessionContext.get_runs()` returning eager immutable `RunGroup`
  snapshots with cached-snapshot `for_tool`/`filter`, `get`, and
  membership-preserving `refresh`);
- raw generated config input for every generated tool: one bare config, one
  homogeneous sequence (one step per config under `{tool}-{index:05d}` index
  keys), or one facade `Steps` collection with its own keys and provenance;
  raw configs and specs of one tool mix in one call, with wrong-tool,
  wrong-backend, and conflicting-invoker rejections at the session bridge;
- the GWAS batching facade (`GwasBatching.split`, composed fluently through
  `ctx.tools.gwas(...).batched(...)`) with canonical sample-set
  ordering, explicit axis validation, percent-encoded bounded keys, and the
  complete/disjoint coverage check; a lone batched spec executes its planned
  split and every mixture around one is rejected at the session bridge;
- generic preflight rejecting empty input, mixed exact config types, and
  differing output paths before any state creation or submission;
- bounded synchronous local subprocess execution (`run`);
- in-process background execution (`submit`) with `get_status()` /
  `poll_for_completion()` monitoring;
- cooperative run cancellation (`ToolRun.cancel(force=False)`): durable
  `cancel.json` requests with a monotonic force merge, a process-local
  live-controller registry for prompt in-process wake-up, coordinator
  control polling that also honors requests written by other processes, and
  the documented v1 orphan ambiguity;
- bounded synchronous Google Cloud Batch execution (one one-task job per
  step) through the `gc-batch` client;
- session-owned run-state backends switching between durable JSON state
  (`JsonRunStateBackend`, atomically reserved `<state_dir>/<run_id>`) and
  process-local in-memory state (`InMemoryRunStateBackend`);
- independently configured local subprocess workspace roots
  (`SubprocessInvoker(workspace_dir=...)`) with exclusively reserved step
  workspaces and exclusive log creation;
- active read-only cross-process inspection;
- schema v3 persisted plans with per-step owned `tool_config`, independent
  nullable backend timing evidence, exact-key manifest decoding, and
  provenance records; valid v2 run families still reopen, preserving stored
  timestamps and durations with legacy_mixed semantics and no inferred
  backend evidence;
- tool-typed results construction from the recorded output root through the
  closed `tool_by_name` + `open_results` dispatch (`GwasResults`,
  `WgrResults`, `RoarDataset`, the LD/MR/pheno-assoc/meta readers, and
  `None` where `open_results` binds the tool to `None`);
- macOS and Linux process-group interruption and cleanup for local jobs.

Not implemented:

- multi-tool orchestration or dependency graphs; mixed-tool runs (one run
  accepts one tool's configs);
- user-defined or custom tool registration, dynamic imports, plugin entry
  points, or code generation for the tool registry (it is closed by
  construction);
- execution resumption, coordinator recovery, invoker-handle reconstruction,
  or reconnection (neither session lookup nor listing resumes
  execution);
- v1 run-state migration: state directories written by the earlier
  single-tool-prototype releases (schema v1) are rejected by the v3 decoder;
  valid v2 run families remain
  readable with legacy_mixed timestamp semantics — historical reads perform
  no migration or rewrite, and older package versions cannot read v3 state;
- remote or shared state roots, automatic in-memory eviction, or automatic
  state/workspace cleanup (failed JSON reservations remain on disk until an
  operator inspects them);
- typed readers for Convert export destinations (PLINK, VCF, BGEN, PGEN, TSV)
  — export runs execute, but `get_results` cannot read their output — and
  Convert chromosome fan-out ownership beyond the caller-supplied config
  list;
- batching facades for tools other than GWAS;
- retries, resume, reconciliation, or run reuse (remote jobs that outlive
  local state need operator cleanup);
- automatic data staging, uploads, or path rewriting for remote jobs;
- Delta or object-store run state;
- detached or cross-process-surviving background execution, and reattachment
  APIs for submitted runs;
- detached background monitoring, or proof that an external cancellation
  request was observed (v1 has no coordinator lease, so an orphaned remote
  job still needs operator cleanup);
- parallel cancellation of multiple remote jobs;
- generic CPU or memory scheduling;
- Windows process-tree cleanup guarantees.

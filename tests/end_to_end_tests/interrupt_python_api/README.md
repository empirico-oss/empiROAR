# Python API Interrupt Suite

This directory contains cooperative-cancellation coverage for long-running
empiroar calls made through the Python API. It uses a subprocess so
the parent can deliver a real `SIGINT` without interrupting pytest itself. No
external services or credentials are required.

## Synchronization And Measurement

`interrupt_helper.py` owns only the reusable subprocess protocol:

- Read stdout on a background thread, so waiting for a marker has a real timeout
  even when the worker emits no output.
- Wait for a command-specific `NATIVE_WORK_STARTED` marker before sending
  `SIGINT` to the worker process group.
- Measure latency from signal delivery to the terminal `INTERRUPTED` marker.
- Optionally wait for a follow-up marker from a second analysis in the same
  interpreter.
- Return markers, timing, exit status, and captured output without asserting
  command semantics.

The GWAS workers emit `NATIVE_WORK_STARTED` when a `*.parquet` path appears under
the run-specific staging directory. This proves native output writing has
started, but does not claim that a staged batch has completed. A fixed delay after a
pre-call `RUN_STARTED` marker is not used, because it could deliver `SIGINT`
during setup or after a fast run. Command-specific exception, latency,
recovery, and exit-code assertions remain in their individual test modules.

## Measured Baseline

Measured on 2026-08-26 with the dev-profile binding at `fa6cb990`, macOS arm64,
Apple M1 Max, Accelerate BLAS, and one native thread:

| Measurement | Result |
|---|---:|
| Fixture shape | 400 samples, 40,000 variants on two chromosomes |
| PLINK-to-roar conversion reported by empiroar | 2.10 s |
| Uninterrupted native `run_gwas` call | 4.614 s |
| Whole worker, including Python fixture generation and conversion | 18.55 s |
| SIGINT-to-`KeyboardInterrupt` before the completion-driven control plane, sent after staged output writing began | 4.290 s |
| Same-interpreter follow-up | completed successfully |

The target is `2.0 s`, materially below the uninterrupted native runtime and well
above the 50 ms Python signal polling cadence. The baseline row above predates
the completion-driven Python control plane, which meets the target,
and both the direct `run_gwas` and exported `run_cli` tests enforce it as a normal
failure while retaining a 180-second subprocess hang timeout for fixture setup,
native-progress synchronization, recovery, and cleanup.

The suite also covers one representative for each remaining execution architecture:

| Case | Architecture | Native progress synchronization | Cancellation output invariant |
|---|---|---|---|
| PCA | block decode plus BLAS/LAPACK | a timer started immediately before `run_pca`; firing after 250 ms proves the Python call is still inside native work | no output table is published; a custom `SIGINT` handler's exact exception type and message are preserved |
| LD report | decode prefetch, backpressure, and pair scan | creation of the flat Parquet output writer | the cancelled file has a readable Parquet footer |
| Variant filter | sequential block processing and direct shard writes | first output Parquet shard | every partial shard is readable and `metadata.json` is absent |
| GWAS | staged-results analysis | first staging Parquet path | no staged result is promoted and no success JSON is emitted |
| `run_cli` | exported CLI dispatch through the Python control plane | first GWAS staging Parquet path | no staged result is promoted and no success JSON is emitted |

Every case enforces a same-interpreter recovery run. PCA also installs a custom
signal handler that raises `CustomSignalError("custom signal exception")`; the
parent asserts that exact type and message rather than accepting a synthesized
`KeyboardInterrupt`.

Measured on 2026-08-27 at `bf4a5516` plus the architecture-representative tests, on the same macOS
arm64 host and one native thread:

| Native case | Uninterrupted runtime | Enforced SIGINT latency |
|---|---:|---:|
| PCA, 400 samples x 40,000 variants, exact solver plus loadings | 7.521 s | < 2.0 s |
| LD report, 40,000 variants and a 100-variant window | 18.815 s | < 2.0 s |
| Variant filter, 80 sequential 500-variant blocks | 3.914 s | < 2.0 s |

The bounds are materially below the corresponding uninterrupted calls. The
180-second timeout remains only a fixture/setup and deadlock guard.

The uninterrupted measurement command for the baseline was:

```bash
/usr/bin/time -p uv run --frozen --no-sync python \
  tests/end_to_end_tests/interrupt_python_api/worker.py
```

## Running

```bash
just py-test tests/end_to_end_tests/interrupt_python_api/
```

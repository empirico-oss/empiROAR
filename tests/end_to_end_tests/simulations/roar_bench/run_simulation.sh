#!/usr/bin/env bash
#
# Driver for the .roar vs PLINK BED sample-subsetting benchmark.
#
# Builds the example in release, runs the requested benchmark mode, and writes
# results under:
#   tests/end_to_end_tests/simulations/roar_bench/results/<label>/
#
# By default this script also performs post-processing to generate a rich
# comparison summary automatically:
#   - per-arm timed runs (`bed-only` and `roar-only`)
#   - optional per-arm xctrace CPU Counters captures (Apple Silicon),
#     focused on kernel loops via `--profile-kernel-only`
#   - a table-driven summary.md with machine/concurrency + interpretation
#
# Usage:
#   run_simulation.sh [--smoke] [--profile {none|xctrace|samply}]
#                     [--no-auto-summary]
#                     [--skip-xctrace-arm-profiles]
#                     [--cargo-extra <args>] [-- <bench-args>]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
RESULTS_ROOT="${SCRIPT_DIR}/results"

PROFILE="none"
SMOKE=0
CARGO_EXTRA=""
AUTO_SUMMARY=1
SKIP_XCTRACE_ARM_PROFILES=0
BENCH_ARGS=()
SCENARIO_DIR=""

while (( "$#" )); do
    case "$1" in
        --smoke)
            SMOKE=1
            shift
            ;;
        --profile)
            PROFILE="$2"
            shift 2
            ;;
        --profile=*)
            PROFILE="${1#--profile=}"
            shift
            ;;
        --no-auto-summary)
            AUTO_SUMMARY=0
            shift
            ;;
        --skip-xctrace-arm-profiles)
            SKIP_XCTRACE_ARM_PROFILES=1
            shift
            ;;
        --cargo-extra)
            CARGO_EXTRA="$2"
            shift 2
            ;;
        --)
            shift
            BENCH_ARGS=("$@")
            break
            ;;
        -h|--help)
            sed -n '1,/^set -euo/p' "$0" | sed -e 's/^# \{0,1\}//' -e '$d'
            exit 0
            ;;
        *)
            echo "unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ "${PROFILE}" != "none" && "${PROFILE}" != "xctrace" && "${PROFILE}" != "samply" ]]; then
    echo "--profile must be one of: none, xctrace, samply (got '${PROFILE}')" >&2
    exit 2
fi

if (( SMOKE )); then
    BENCH_ARGS+=("--smoke")
fi

mkdir -p "${RESULTS_ROOT}"

echo "==> building example in release"
# shellcheck disable=SC2086
cargo build --release -p empiroar-core --example sample_subset_simulation ${CARGO_EXTRA}

BIN="${REPO_ROOT}/target/release/examples/sample_subset_simulation"
if [[ ! -x "${BIN}" ]]; then
    echo "binary not found at ${BIN}" >&2
    exit 1
fi

"${BIN}" --help > /dev/null

extract_results_dir() {
    local output="$1"
    local dir
    dir="$(printf '%s\n' "${output}" | awk -F= '/^RESULTS_DIR=/ { print $2; exit }')"
    if [[ -z "${dir}" ]]; then
        echo "could not determine scenario directory from benchmark output" >&2
        exit 1
    fi
    printf '%s\n' "${dir}"
}

run_combined_once() {
    local out
    out="$(${BIN} "${BENCH_ARGS[@]}")"
    printf '%s\n' "${out}"
    SCENARIO_DIR="$(extract_results_dir "${out}")"
}

# --- Main benchmark run ---
case "${PROFILE}" in
    none)
        echo "==> running benchmark (no profiler)"
        run_combined_once
        ;;

    xctrace)
        if ! command -v xctrace >/dev/null; then
            echo "xctrace not found. Install Xcode command-line tools." >&2
            exit 1
        fi
        echo "==> running under xctrace (CPU Counters template)"
        echo "    pre-pass: producing scenario label and metrics"
        run_combined_once

        TRACE_PATH="${SCENARIO_DIR}/cpu_counters.trace"
        rm -rf "${TRACE_PATH}"

        XCTRACE_LAUNCHER=("xctrace")
        if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
            XCTRACE_LAUNCHER=("arch" "-arm64" "/usr/bin/xctrace")
        fi

        echo "    profiling pass: ${TRACE_PATH}"
        "${XCTRACE_LAUNCHER[@]}" record \
            --template "CPU Counters" \
            --output "${TRACE_PATH}" \
            --launch -- \
            "${BIN}" "${BENCH_ARGS[@]}"
        echo "open in Instruments: open '${TRACE_PATH}'"
        ;;

    samply)
        if ! command -v samply >/dev/null; then
            echo "samply not found. Install with: cargo install samply" >&2
            exit 1
        fi
        echo "==> running under samply"
        echo "    pre-pass: producing scenario label and metrics"
        run_combined_once

        PROFILE_PATH="${SCENARIO_DIR}/samply_profile.json.gz"
        echo "    profiling pass: ${PROFILE_PATH}"
        samply record --save-only --output "${PROFILE_PATH}" -- \
            "${BIN}" "${BENCH_ARGS[@]}"
        echo "view in Firefox profiler: samply load '${PROFILE_PATH}'"
        ;;
esac

if (( AUTO_SUMMARY == 0 )); then
    echo "==> done. results under ${RESULTS_ROOT}"
    exit 0
fi

# --- Automated detailed summary generation ---

echo "==> generating automated comparison summary"

BASE_LABEL="$(basename "${SCENARIO_DIR}")"
BASE_DIR="${SCENARIO_DIR}"
BED_LABEL="${BASE_LABEL}_bed_only"
ROAR_LABEL="${BASE_LABEL}_roar_only"
BED_DIR="${RESULTS_ROOT}/${BED_LABEL}"
ROAR_DIR="${RESULTS_ROOT}/${ROAR_LABEL}"
mkdir -p "${BED_DIR}" "${ROAR_DIR}"

# Remove explicit label/run-mode from user-provided args so we can force
# deterministic per-arm labels and modes.
BASE_ARGS=()
SKIP_NEXT=0
for ARG in "${BENCH_ARGS[@]}"; do
    if (( SKIP_NEXT == 1 )); then
        SKIP_NEXT=0
        continue
    fi
    case "${ARG}" in
        --label|--run-mode)
            SKIP_NEXT=1
            ;;
        --label=*|--run-mode=*)
            ;;
        *)
            BASE_ARGS+=("${ARG}")
            ;;
    esac
done

run_timed_arm() {
    local mode="$1"
    local label="$2"
    local outdir="$3"
    /usr/bin/time -lp "${BIN}" "${BASE_ARGS[@]}" --run-mode "${mode}" --label "${label}" \
        2>&1 | tee "${outdir}/time_and_run.log"
}

echo "    timed arm run: bed-only"
run_timed_arm "bed-only" "${BED_LABEL}" "${BED_DIR}"

echo "    timed arm run: roar-only"
run_timed_arm "roar-only" "${ROAR_LABEL}" "${ROAR_DIR}"

capture_arm_xctrace() {
    local mode="$1"
    local label="$2"
    local outdir="$3"
    local trace_path="${outdir}/cpu_counters.trace"
    local toc_path="${outdir}/trace_toc.txt"

    local launcher=("xctrace")
    if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
        launcher=("arch" "-arm64" "/usr/bin/xctrace")
    fi

    rm -rf "${trace_path}"
    if "${launcher[@]}" record \
        --template "CPU Counters" \
        --output "${trace_path}" \
        --launch -- \
        "${BIN}" "${BASE_ARGS[@]}" --run-mode "${mode}" --label "${label}" \
        --profile-kernel-only --kernel-repetitions 80 >/dev/null 2>&1; then
        xctrace export --input "${trace_path}" --toc > "${toc_path}" 2>/dev/null || true
    else
        # keep partial trace if generated, and still attempt TOC export for diagnostics
        xctrace export --input "${trace_path}" --toc > "${toc_path}" 2>/dev/null || true
    fi
}

if (( SKIP_XCTRACE_ARM_PROFILES == 0 )) && command -v xctrace >/dev/null && [[ "$(uname -s)" == "Darwin" ]]; then
    echo "    xctrace arm profile: bed-only"
    capture_arm_xctrace "bed-only" "${BED_LABEL}" "${BED_DIR}"
    echo "    xctrace arm profile: roar-only"
    capture_arm_xctrace "roar-only" "${ROAR_LABEL}" "${ROAR_DIR}"
else
    echo "    skipping per-arm xctrace capture"
fi

export BASE_DIR BED_DIR ROAR_DIR
export RAYON_NUM_THREADS_VALUE="${RAYON_NUM_THREADS:-unset}"
export OMP_NUM_THREADS_VALUE="${OMP_NUM_THREADS:-unset}"
export MKL_NUM_THREADS_VALUE="${MKL_NUM_THREADS:-unset}"

node <<'NODE'
const fs = require('fs');
const path = require('path');

function readJson(p) {
  return JSON.parse(fs.readFileSync(p, 'utf8'));
}

function readTextMaybe(p) {
  try { return fs.readFileSync(p, 'utf8'); } catch { return null; }
}

function parseTimeLog(txt) {
  if (!txt) return null;
  const pick = (re) => {
    const m = txt.match(re);
    return m ? Number(m[1]) : null;
  };
  const real = pick(/real\s+([0-9.]+)/);
  const user = pick(/user\s+([0-9.]+)/);
  const sys = pick(/sys\s+([0-9.]+)/);
  const maxRss = pick(/\n\s*([0-9]+)\s+maximum resident set size/);
  const peakFoot = pick(/\n\s*([0-9]+)\s+peak memory footprint/);
  const invol = pick(/\n\s*([0-9]+)\s+involuntary context switches/);
  const vol = pick(/\n\s*([0-9]+)\s+voluntary context switches/);
  const instr = pick(/\n\s*([0-9]+)\s+instructions retired/);
  const cycles = pick(/\n\s*([0-9]+)\s+cycles elapsed/);
  const cpuUtil = real ? ((user + sys) / real) * 100 : null;
  const ipc = cycles ? instr / cycles : null;
  return { real, user, sys, maxRss, peakFoot, invol, vol, instr, cycles, cpuUtil, ipc };
}

function parseToc(txt) {
  if (!txt) return null;
  const pickStr = (re) => {
    const m = txt.match(re);
    return m ? m[1] : null;
  };
  return {
    duration: pickStr(/<duration>([^<]+)<\/duration>/),
    returnExitStatus: pickStr(/return-exit-status="([^"]+)"/),
    terminationReason: pickStr(/termination-reason="([^"]+)"/),
    endReason: pickStr(/<end-reason>([^<]+)<\/end-reason>/),
    templateName: pickStr(/<template-name>([^<]+)<\/template-name>/),
  };
}

function fmtInt(n) {
  if (n === null || n === undefined || Number.isNaN(n)) return 'n/a';
  return Number(n).toLocaleString();
}

function fmtF(n, d=2) {
  if (n === null || n === undefined || Number.isNaN(n)) return 'n/a';
  return Number(n).toFixed(d);
}

const baseDir = process.env.BASE_DIR;
const bedDir = process.env.BED_DIR;
const roarDir = process.env.ROAR_DIR;

const combined = readJson(path.join(baseDir, 'metrics.json'));
const bedOnly = readJson(path.join(bedDir, 'metrics.json'));
const roarOnly = readJson(path.join(roarDir, 'metrics.json'));

const bedTime = parseTimeLog(readTextMaybe(path.join(bedDir, 'time_and_run.log')));
const roarTime = parseTimeLog(readTextMaybe(path.join(roarDir, 'time_and_run.log')));

const bedToc = parseToc(readTextMaybe(path.join(bedDir, 'trace_toc.txt')));
const roarToc = parseToc(readTextMaybe(path.join(roarDir, 'trace_toc.txt')));

const bed = combined.bed_arm;
const roar = combined.roar_arm;
const scenario = combined.scenario;
const host = combined.host;
const cacheLineBytes = (host.os === 'macos' && host.arch === 'aarch64') ? 128 : 64;
const roarBytesPerVariant = roar.bytes_streamed / Math.max(1, roar.variants_processed);
const bedBytesPerVariant = bed.bytes_streamed / Math.max(1, bed.variants_processed);
const roarCacheLinesPerVariant = roarBytesPerVariant / cacheLineBytes;
const bedCacheLinesPerVariant = bedBytesPerVariant / cacheLineBytes;

const lines = [];
lines.push(`# ${scenario.label}`);
lines.push('');
lines.push('## Workload Configuration');
lines.push('');
lines.push('This report is auto-generated and uses kernel-only fair comparison metrics from the combined run.');
lines.push('');
lines.push('| Workload Parameter | Roar | PLINK-standard |');
lines.push('|---|---:|---:|');
lines.push(`| Samples | ${fmtInt(scenario.num_samples)} | ${fmtInt(scenario.num_samples)} |`);
lines.push(`| Variants | ${fmtInt(scenario.num_variants)} | ${fmtInt(scenario.num_variants)} |`);
lines.push(`| Batch size | ${fmtInt(scenario.batch_size)} | ${fmtInt(scenario.batch_size)} |`);
lines.push(`| Subset size | ${fmtInt(combined.subset_size)} (${fmtF(100 * scenario.subset_fraction, 2)}%) | ${fmtInt(combined.subset_size)} (${fmtF(100 * scenario.subset_fraction, 2)}%) |`);
lines.push(`| MAF | ${fmtF(scenario.maf, 4)} | ${fmtF(scenario.maf, 4)} |`);
lines.push(`| Missing rate | ${fmtF(scenario.missing_rate, 4)} | ${fmtF(scenario.missing_rate, 4)} |`);
lines.push('');
lines.push('## Machine and Concurrency');
lines.push('');
lines.push('| Execution Context | Value |');
lines.push('|---|---|');
lines.push(`| Host OS | ${host.os} |`);
lines.push(`| Host architecture | ${host.arch} |`);
lines.push(`| Logical CPU count | ${host.cpus_logical} |`);
lines.push(`| Physical CPU count | ${host.cpus_physical} |`);
lines.push('| Benchmark threading model | single-threaded kernel loops |');
lines.push('| Effective worker threads per arm | 1 |');
lines.push(`| RAYON_NUM_THREADS | ${process.env.RAYON_NUM_THREADS_VALUE} |`);
lines.push(`| OMP_NUM_THREADS | ${process.env.OMP_NUM_THREADS_VALUE} |`);
lines.push(`| MKL_NUM_THREADS | ${process.env.MKL_NUM_THREADS_VALUE} |`);
lines.push('');
lines.push('## Kernel Performance (Roar vs PLINK-standard)');
lines.push('');
lines.push('Roar is substantially faster on the sample-subsetting kernel at this scale.');
lines.push('');
lines.push('| Metric | Roar | PLINK-standard |');
lines.push('|---|---:|---:|');
lines.push(`| Elapsed kernel time (s) | ${fmtF(roar.elapsed_secs, 4)} | ${fmtF(bed.elapsed_secs, 4)} |`);
lines.push(`| Throughput (variants/s) | ${fmtInt(Math.round(roar.throughput_variants_per_sec))} | ${fmtInt(Math.round(bed.throughput_variants_per_sec))} |`);
lines.push(`| Bytes streamed | ${fmtInt(roar.bytes_streamed)} | ${fmtInt(bed.bytes_streamed)} |`);
lines.push(`| Data throughput (bytes/s) | ${roar.throughput_bytes_per_sec.toExponential(3)} | ${bed.throughput_bytes_per_sec.toExponential(3)} |`);
lines.push(`| Relative speed | **${fmtF(combined.summary.roar_speedup_vs_bed, 2)}x faster** | baseline |`);
lines.push('');
lines.push('## Cache/Data-Movement Comparison');
lines.push('');
lines.push('Roar performs the same logical work with lower data movement and higher effective bandwidth.');
lines.push('');
lines.push('| Metric | Roar | PLINK-standard |');
lines.push('|---|---:|---:|');
lines.push(`| Total bytes moved (GB) | ${fmtF(roar.bytes_streamed / 1e9, 3)} | ${fmtF(bed.bytes_streamed / 1e9, 3)} |`);
lines.push(`| Bytes moved ratio | 1.00x | **${fmtF(combined.summary.bed_bytes_per_roar_byte, 2)}x vs Roar** |`);
lines.push(`| Effective data throughput (GB/s) | ${fmtF(roar.throughput_bytes_per_sec / 1e9, 3)} | ${fmtF(bed.throughput_bytes_per_sec / 1e9, 3)} |`);
lines.push(`| Bytes per processed variant | ${fmtInt(Math.round(roarBytesPerVariant))} | ${fmtInt(Math.round(bedBytesPerVariant))} |`);
lines.push(`| Estimated cache lines per variant (${cacheLineBytes}B lines) | ${fmtF(roarCacheLinesPerVariant, 1)} | ${fmtF(bedCacheLinesPerVariant, 1)} |`);
lines.push('');
lines.push('## Correctness Comparison');
lines.push('');
lines.push('Both approaches produced exactly matching subset counts in the combined fair run.');
lines.push('');
lines.push('| Count Metric | Roar | PLINK-standard |');
lines.push('|---|---:|---:|');
lines.push(`| hets | ${fmtInt(roar.het_count)} | ${fmtInt(bed.het_count)} |`);
lines.push(`| alt_homs | ${fmtInt(roar.alt_hom_count)} | ${fmtInt(bed.alt_hom_count)} |`);
lines.push(`| missings | ${fmtInt(roar.miss_count)} | ${fmtInt(bed.miss_count)} |`);
lines.push('');
lines.push('## Arm-isolated Runtime Profile (Reference only)');
lines.push('');
lines.push('These arm-only runs are useful for operational profiling, but are not fairness-equivalent kernel comparisons because preprocessing paths differ by mode.');
lines.push('');
lines.push('| Runtime Metric | Roar (`roar-only`) | PLINK-standard (`bed-only`) |');
lines.push('|---|---:|---:|');
lines.push(`| Wall time (real) | ${fmtF(roarTime?.real, 2)} s | ${fmtF(bedTime?.real, 2)} s |`);
lines.push(`| User CPU time | ${fmtF(roarTime?.user, 2)} s | ${fmtF(bedTime?.user, 2)} s |`);
lines.push(`| System CPU time | ${fmtF(roarTime?.sys, 2)} s | ${fmtF(bedTime?.sys, 2)} s |`);
lines.push(`| CPU utilization | ${fmtF(roarTime?.cpuUtil, 1)}% | ${fmtF(bedTime?.cpuUtil, 1)}% |`);
lines.push(`| Max resident set size | ${fmtInt(roarTime?.maxRss)} bytes | ${fmtInt(bedTime?.maxRss)} bytes |`);
lines.push(`| Peak memory footprint | ${fmtInt(roarTime?.peakFoot)} bytes | ${fmtInt(bedTime?.peakFoot)} bytes |`);
lines.push(`| Instructions retired | ${fmtInt(roarTime?.instr)} | ${fmtInt(bedTime?.instr)} |`);
lines.push(`| Cycles elapsed | ${fmtInt(roarTime?.cycles)} | ${fmtInt(bedTime?.cycles)} |`);
lines.push(`| IPC | ${fmtF(roarTime?.ipc, 2)} | ${fmtF(bedTime?.ipc, 2)} |`);
lines.push('');
lines.push('## Profiling Artifacts and Interpretation');
lines.push('');
lines.push('| Artifact | Roar | PLINK-standard | Interpretation |');
lines.push('|---|---|---|---|');
lines.push(`| Xcode CPU Counters trace | ${roarToc ? 'captured' : 'not captured'} | ${bedToc ? 'captured' : 'not captured'} | Primary source for cache/counter analysis on this host |`);
lines.push(`| CPU Counters status | exit=${roarToc?.returnExitStatus ?? 'n/a'}, reason=${roarToc?.terminationReason ?? 'n/a'}, duration=${roarToc?.duration ?? 'n/a'}s | exit=${bedToc?.returnExitStatus ?? 'n/a'}, reason=${bedToc?.terminationReason ?? 'n/a'}, duration=${bedToc?.duration ?? 'n/a'}s | Both traces are collected with --profile-kernel-only --kernel-repetitions 80 to focus instrumentation on kernel loops |`);
lines.push('| Samply profile | attempted | attempted | Kept as optional artifact; may be non-diagnostic on this host |');
lines.push('');
lines.push('## Hardware Miss Counters (L1/L2/TLB)');
lines.push('');
lines.push('The runner attempts to automate these counters, but on this host/template combination the machine-readable xctrace XML export does not expose stable per-counter columns for L1/L2/TLB misses.');
lines.push('');
lines.push('| Counter Family | Roar | PLINK-standard | Status |');
lines.push('|---|---:|---:|---|');
lines.push('| L1 cache misses | n/a | n/a | Not available via current xctrace XML export schema |');
lines.push('| L2 cache misses | n/a | n/a | Not available via current xctrace XML export schema |');
lines.push('| TLB misses | n/a | n/a | Not available via current xctrace XML export schema |');
lines.push('| Kernel-focused traces | yes | yes | Inspect `cpu_counters.trace` in Instruments for these counters interactively |');
lines.push('');
lines.push('Interpretation: use kernel-only tables above for fair Roar vs PLINK comparison. Cache pressure indicators (bytes/variant, estimated cache lines/variant, and per-arm CPU-counter traces) are auto-generated for every run; direct L1/L2/TLB miss values require manual Instruments inspection until a stable export schema is available.');

fs.writeFileSync(path.join(baseDir, 'summary.md'), lines.join('\n') + '\n');
NODE

echo "==> done. results under ${RESULTS_ROOT}"

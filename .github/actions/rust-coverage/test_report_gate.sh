#!/usr/bin/env bash
# Floor-check seam for the rust-coverage action.
#
# Runs the real check_coverage_floors.sh against llvm-cov-shaped JSON fixtures:
# one below a floor (must fail, naming the metric) and one at or above every
# floor (must pass). Also documents the parallel-report protocol: extra reports
# may run together only after profraw has been merged once and *.profraw deleted,
# so two cargo llvm-cov report processes cannot race llvm-profdata merge.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
check="${here}/check_coverage_floors.sh"
tmpdir=$(mktemp -d)
trap 'rm -rf "$tmpdir"' EXIT

bash -n "$check"
bash -n "$0"

write_summary() {
  local path=$1 regions=$2 functions=$3 lines=$4
  jq -n \
    --argjson regions "$regions" \
    --argjson functions "$functions" \
    --argjson lines "$lines" \
    '{data: [{totals: {regions: {percent: $regions}, functions: {percent: $functions}, lines: {percent: $lines}}}]}' \
    >"$path"
}

floor_regions=71.57
floor_functions=68.72
floor_lines=70.98

below="${tmpdir}/below.json"
above="${tmpdir}/above.json"
write_summary "$below" 72.57 67.00 71.98
write_summary "$above" 72.57 69.72 71.98

echo "=== below-floor fixture (expect failure, functions named) ==="
set +e
below_out=$("$check" "$below" "$floor_regions" "$floor_functions" "$floor_lines" 2>&1)
below_status=$?
set -e
printf '%s\n' "$below_out"
if [[ "$below_status" -eq 0 ]]; then
  echo "FAIL: below-floor fixture exited 0" >&2
  exit 1
fi
if ! grep -q '::error::functions coverage' <<<"$below_out"; then
  echo "FAIL: below-floor fixture did not name the functions metric" >&2
  exit 1
fi
if grep -q '::error::regions coverage' <<<"$below_out"; then
  echo "FAIL: below-floor fixture failed a metric that was above its floor" >&2
  exit 1
fi
echo "below-floor fixture failed as expected (exit ${below_status})"

echo "=== above-floor fixture (expect pass) ==="
above_out=$("$check" "$above" "$floor_regions" "$floor_functions" "$floor_lines" 2>&1)
above_status=$?
printf '%s\n' "$above_out"
if [[ "$above_status" -ne 0 ]]; then
  echo "FAIL: above-floor fixture exited ${above_status}" >&2
  exit 1
fi
echo "above-floor fixture passed"

# Parallel-report protocol (not a second llvm-cov invocation). Two background
# writers stand in for html and lcov reports. They must not start until the
# single merge has finished and *.profraw is gone; otherwise both would merge
# into the same <workspace>.profdata. The guard here is the deletion step that
# action.yml runs before launching reports: after it, no profraw remains for a
# later report to merge, so the two writers only read the existing profdata.
echo "=== parallel-report guard (profraw deleted before background writers) ==="
profraw_dir="${tmpdir}/llvm-cov-target"
mkdir -p "$profraw_dir"
: >"${profraw_dir}/default_1.profraw"
: >"${profraw_dir}/workspace.profdata"
find "$profraw_dir" -name '*.profraw' -delete
if find "$profraw_dir" -name '*.profraw' | grep -q .; then
  echo "FAIL: profraw remained after the pre-report delete" >&2
  exit 1
fi
if [[ ! -f "${profraw_dir}/workspace.profdata" ]]; then
  echo "FAIL: profdata was deleted along with profraw" >&2
  exit 1
fi
status_html="${tmpdir}/html.status"
status_lcov="${tmpdir}/lcov.status"
(
  # Writer stands in for `cargo llvm-cov report --html`. It must observe no
  # profraw (merge already done) and must not remove profdata.
  if find "$profraw_dir" -name '*.profraw' | grep -q .; then
    echo 1 >"$status_html"
  else
    echo 0 >"$status_html"
  fi
) &
(
  if find "$profraw_dir" -name '*.profraw' | grep -q .; then
    echo 1 >"$status_lcov"
  else
    echo 0 >"$status_lcov"
  fi
) &
wait
if [[ "$(cat "$status_html")" != 0 || "$(cat "$status_lcov")" != 0 ]]; then
  echo "FAIL: a background writer still saw profraw" >&2
  exit 1
fi
if [[ ! -f "${profraw_dir}/workspace.profdata" ]]; then
  echo "FAIL: background writers removed profdata" >&2
  exit 1
fi
echo "parallel-report guard passed (profraw gone, profdata kept, both writers exited 0)"
echo "all report-gate checks passed"

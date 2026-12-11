#!/usr/bin/env bash
# Enforce workspace coverage floors from a cargo-llvm-cov JSON summary.
#
# cargo-llvm-cov --fail-under-* emits the requested report and then a second
# full JSON export (get_json does not pass --summary-only). Read the summary
# the caller already produced instead of invoking llvm-cov again.
#
# Usage: check_coverage_floors.sh <summary.json> <regions> <functions> <lines>
# Percents are read from .data[0].totals.{regions,functions,lines}.percent.
# Exits 0 when every percent is >= its floor; otherwise prints ::error:: lines
# naming each short metric and exits 1.
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "::error::usage: check_coverage_floors.sh <summary.json> <regions> <functions> <lines>" >&2
  exit 2
fi

summary=$1
floor_regions=$2
floor_functions=$3
floor_lines=$4

if [[ ! -f "$summary" ]]; then
  echo "::error::coverage summary not found: ${summary}" >&2
  exit 1
fi

if ! jq -e '.data[0].totals.regions.percent != null and .data[0].totals.functions.percent != null and .data[0].totals.lines.percent != null' "$summary" >/dev/null; then
  echo "::error::Could not read coverage totals from ${summary} (expected .data[0].totals.{regions,functions,lines}.percent)." >&2
  exit 1
fi

mapfile -t pcts < <(jq -r '.data[0].totals | [.regions.percent, .functions.percent, .lines.percent] | .[]' "$summary")
regions=${pcts[0]}
functions=${pcts[1]}
lines=${pcts[2]}

echo "coverage totals: regions ${regions}% (floor ${floor_regions}%) functions ${functions}% (floor ${floor_functions}%) lines ${lines}% (floor ${floor_lines}%)"

failed=0
check() {
  local metric=$1
  local actual=$2
  local floor=$3
  # Numeric compare. jq returns true when actual >= floor; a non-numeric floor
  # is a caller bug and fails closed.
  if ! jq -e -n --argjson actual "$actual" --argjson floor "$floor" '$actual >= $floor' >/dev/null; then
    echo "::error::${metric} coverage ${actual}% is below floor ${floor}%" >&2
    failed=1
  fi
}

check regions "$regions" "$floor_regions"
check functions "$functions" "$floor_functions"
check lines "$lines" "$floor_lines"

exit "$failed"

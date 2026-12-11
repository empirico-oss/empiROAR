#!/usr/bin/env bash
# Reference-alignment oracle: synthetic PLINK fixtures vs empiroar round-trip + PLINK 1.9 stats.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ORACLE_DIR="$ROOT/tests/plink_reference_oracle"
WORKDIR="${WORKDIR:-$(mktemp -d "${TMPDIR:-/tmp}/empiroar-plink-oracle.XXXXXX")}"

PLINK="${PLINK:-plink}"
PLINK="$(command -v "$PLINK" || echo "$PLINK")"
EMPIROAR="${EMPIROAR:-$ROOT/target/debug/empiroar}"

echo "Oracle workspace: $WORKDIR"
echo "PLINK: $PLINK"
echo "EMPIROAR: $EMPIROAR"

if [[ ! -x "$PLINK" ]]; then
  echo "ERROR: PLINK not found at '$PLINK'. Set PLINK=/path/to/plink" >&2
  exit 1
fi

if xattr -l "$PLINK" 2>/dev/null | grep -q com.apple.quarantine; then
  echo "NOTE: Removing macOS quarantine attribute from PLINK (required for first local run)"
  xattr -d com.apple.quarantine "$PLINK" 2>/dev/null || true
fi

echo "Building empiroar (debug)..."
cargo build --manifest-path "$ROOT/Cargo.toml" -p empiroar-cli --bin empiroar >/dev/null

bash "$ORACLE_DIR/generate_fixtures.sh" "$WORKDIR/fixtures"

validate_report_simple() {
  local report_path="$1"
  local expected_path="$2"
  local exp_kept exp_skipped
  exp_kept="$(jq -r '.with_reference.total_kept' "$expected_path")"
  exp_skipped="$(jq -r '.with_reference.total_skipped' "$expected_path")"
  local got_kept got_skipped
  got_kept="$(jq -r '.report.total_kept' "$report_path")"
  got_skipped="$(jq -r '.report.total_skipped' "$report_path")"
  if [[ "$got_kept" != "$exp_kept" || "$got_skipped" != "$exp_skipped" ]]; then
    echo "  report mismatch: kept $got_kept (exp $exp_kept) skipped $got_skipped (exp $exp_skipped)" >&2
    return 1
  fi
  local key val
  while IFS=$'\t' read -r key val; do
    [[ -n "$key" ]] || continue
    local got
    got="$(jq -r --arg k "$key" '.report.kept_by_status[$k] // 0' "$report_path")"
    if [[ "$got" != "$val" ]]; then
      echo "  kept_by_status[$key]: got $got expected $val" >&2
      return 1
    fi
  done < <(jq -r '.with_reference.kept_by_status | to_entries[] | "\(.key)\t\(.value)"' "$expected_path")
  while IFS=$'\t' read -r key val; do
    [[ -n "$key" ]] || continue
    local got
    got="$(jq -r --arg k "$key" '.report.skip_counts[$k] // 0' "$report_path")"
    if [[ "$got" != "$val" ]]; then
      echo "  skip_counts[$key]: got $got expected $val" >&2
      return 1
    fi
  done < <(jq -r '.with_reference.skip_counts | to_entries[] | "\(.key)\t\(.value)"' "$expected_path")
  echo "  conversion_report.json OK"
}

run_case() {
  local fixture_name="$1"
  local use_reference="$2"
  local case_dir="$WORKDIR/runs/$fixture_name/ref_${use_reference}"
  local fixture_dir="$WORKDIR/fixtures/$fixture_name"
  local expected="$fixture_dir/expected.json"

  mkdir -p "$case_dir"
  echo
  echo "=== CASE $fixture_name (reference=$use_reference) ==="

  local -a convert_args=(
    convert
    --bed "$fixture_dir/input.bed"
    --bim "$fixture_dir/input.bim"
    --fam "$fixture_dir/input.fam"
    --output "$case_dir/roar"
    --working-dir "$case_dir/work"
    --write-mode overwrite
    --optimize-layout=false
    --threads 1
  )
  if [[ "$use_reference" == "true" ]]; then
    convert_args+=(--reference "$fixture_dir/ref.fa")
  fi

  "$EMPIROAR" "${convert_args[@]}"

  if [[ "$use_reference" == "true" ]]; then
    validate_report_simple "$case_dir/roar/conversion_report.json" "$expected" || return 1
  else
    local exp_kept got
    exp_kept="$(jq -r '.without_reference.total_kept' "$expected")"
    got="$(jq -r '.total_entity_count' "$case_dir/roar/metadata.json")"
    if [[ "$got" != "$exp_kept" ]]; then
      echo "  metadata.json: expected $exp_kept variants, got $got" >&2
      return 1
    fi
    echo "  metadata.json OK ($got variants, no reference report)"
  fi

  "$EMPIROAR" convert \
    --from roar \
    --input "$case_dir/roar" \
    --to plink \
    --output "$case_dir/exported" \
    --working-dir "$case_dir/work" \
    --write-mode overwrite \
    --optimize-layout=false \
    --threads 1

  local -a kept_positions=()
  if [[ "$use_reference" == "true" ]]; then
    while IFS= read -r pos; do
      kept_positions+=("$pos")
    done < <(jq -r '.with_reference.kept_positions[]' "$expected")
  else
    while IFS= read -r pos; do
      kept_positions+=("$pos")
    done < <(jq -r '.without_reference.kept_positions[]' "$expected")
  fi

  bash "$ORACLE_DIR/compare_with_plink.sh" \
    --plink "$PLINK" \
    --work "$case_dir/plink_work" \
    --original-prefix "$fixture_dir/input" \
    --exported-prefix "$case_dir/exported" \
    --kept-positions "${kept_positions[@]}"
}

run_report_only_case() {
  local fixture_name="$1"
  local case_dir="$WORKDIR/runs/$fixture_name/ref_true"
  local fixture_dir="$WORKDIR/fixtures/$fixture_name"
  local expected="$fixture_dir/expected.json"

  mkdir -p "$case_dir"
  echo
  echo "=== CASE $fixture_name (reference=true, report-only) ==="

  "$EMPIROAR" convert \
    --bed "$fixture_dir/input.bed" \
    --bim "$fixture_dir/input.bim" \
    --fam "$fixture_dir/input.fam" \
    --output "$case_dir/roar" \
    --reference "$fixture_dir/ref.fa" \
    --working-dir "$case_dir/work" \
    --write-mode overwrite \
    --optimize-layout=false \
    --threads 1

  validate_report_simple "$case_dir/roar/conversion_report.json" "$expected" || return 1
  local got
  got="$(jq -r '.total_entity_count' "$case_dir/roar/metadata.json")"
  if [[ "$got" != "0" ]]; then
    echo "  expected 0 variants in roar, got $got" >&2
    return 1
  fi
  echo "  skip-only case OK (PLINK cannot ingest multiallelic BIM)"
}

FAILURES=0
run_case snv true || FAILURES=$((FAILURES + 1))
run_case snv false || FAILURES=$((FAILURES + 1))
run_case indel true || FAILURES=$((FAILURES + 1))
run_report_only_case multiallelic || FAILURES=$((FAILURES + 1))

echo
if [[ "$FAILURES" -eq 0 ]]; then
  echo "ALL ORACLE CASES PASSED"
  echo "Workspace retained at: $WORKDIR"
  exit 0
fi

echo "$FAILURES oracle case(s) FAILED (workspace: $WORKDIR)" >&2
exit 1

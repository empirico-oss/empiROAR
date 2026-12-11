#!/usr/bin/env bash
# VCF oracle: synthetic VCF fixtures through empiroar convert, checked against bcftools.
#
# Covers both directions of `empiroar convert`: `--from vcf` ingest and
# `--to vcf` export, plus the cohort-level refusals that must happen before
# anything is written, plus a VCF -> ROAR -> VCF -> ROAR round trip.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ORACLE_DIR="$ROOT/tests/vcf_reference_oracle"
WORKDIR="${WORKDIR:-$(mktemp -d "${TMPDIR:-/tmp}/empiroar-vcf-oracle.XXXXXX")}"

BCFTOOLS="${BCFTOOLS:-$(command -v bcftools || true)}"
EMPIROAR="${EMPIROAR:-$ROOT/target/debug/empiroar}"

echo "Oracle workspace: $WORKDIR"
echo "BCFTOOLS: ${BCFTOOLS:-<not found>}"
echo "EMPIROAR: $EMPIROAR"

if [[ -z "$BCFTOOLS" || ! -x "$BCFTOOLS" ]]; then
  echo "ERROR: bcftools not found. Install htslib/bcftools or set BCFTOOLS=/path/to/bcftools" >&2
  exit 1
fi
for tool in bgzip tabix jq; do
  command -v "$tool" >/dev/null 2>&1 || {
    echo "ERROR: '$tool' not found on PATH (bgzip/tabix ship with htslib alongside bcftools)" >&2
    exit 1
  }
done
"$BCFTOOLS" --version | head -1

echo "Building empiroar (debug)..."
cargo build --manifest-path "$ROOT/Cargo.toml" -p empiroar-cli --bin empiroar >/dev/null

bash "$ORACLE_DIR/generate_fixtures.sh" "$WORKDIR/fixtures"

# --- shared steps -------------------------------------------------------------

# Ingest tallies are the part of a VCF conversion that the dataset itself cannot
# tell you afterwards: which rule and FORMAT field made the calls, and what the
# reference check found. Both are asserted here against the fixture's expected
# JSON, field by field, so a new counter cannot quietly appear as zero.
validate_ingest_report() {
  local report="$1" expected="$2"
  local ok=0 key exp got
  while IFS=$'\t' read -r key exp; do
    [[ -n "$key" ]] || continue
    got="$(jq -r --arg k "$key" '.[$k] // 0' "$report")"
    if [[ "$got" != "$exp" ]]; then
      echo "  vcf_ingest_report.json[$key]: got $got expected $exp" >&2
      ok=1
    fi
  done < <(jq -r '(.report + .reference_check) | to_entries[] | "\(.key)\t\(.value)"' "$expected")
  exp="$(jq -S -c '.hard_calls' "$expected")"
  got="$(jq -S -c '.hard_calls' "$report")"
  if [[ "$got" != "$exp" ]]; then
    echo "  vcf_ingest_report.json[hard_calls]: got $got expected $exp" >&2
    ok=1
  fi
  [[ "$ok" -eq 0 ]] || return 1
  echo "  vcf_ingest_report.json OK ($(jq -c '{rows, hard_calls}' "$report"))"
}

# `metadata.json` records the same rule the report does.
validate_metadata_hard_calls() {
  local metadata="$1" expected="$2"
  local exp got
  exp="$(jq -S -c '.hard_calls' "$expected")"
  got="$(jq -S -c '.hard_calls' "$metadata")"
  if [[ "$got" != "$exp" ]]; then
    echo "  metadata.json[hard_calls]: got $got expected $exp" >&2
    return 1
  fi
  echo "  metadata.json hard_calls OK ($got)"
}

validate_row_count() {
  local metadata="$1" expected="$2"
  local exp got
  exp="$(jq -r '.rows' "$expected")"
  got="$(jq -r '.total_entity_count' "$metadata")"
  if [[ "$got" != "$exp" ]]; then
    echo "  metadata.json: $got variants, expected $exp" >&2
    return 1
  fi
  echo "  metadata.json OK ($got variants)"
}

# One fixture, end to end. `--reference` plus `--vcf-reference-check` is on for
# every case: it is report-only, so it cannot change the genotypes the rest of
# the comparison is about, and it makes the REF tallies part of every run.
run_case() {
  local fixture="$1"
  local fixture_dir="$WORKDIR/fixtures/$fixture"
  local case_dir="$WORKDIR/runs/$fixture"
  local expected="$fixture_dir/expected.json"

  mkdir -p "$case_dir"
  echo
  echo "=== CASE $fixture ==="

  # The rule a fixture is read by, when its header declares DS or GP.
  local hard_call_args=()
  while IFS= read -r arg; do
    hard_call_args+=("$arg")
  done < <(jq -r '.convert_args // [] | .[]' "$expected")

  "$EMPIROAR" --threads 1 convert \
    --from vcf \
    --vcf "$fixture_dir/input.vcf.gz" \
    --output "$case_dir/roar" \
    --working-dir "$case_dir/work" \
    --write-mode overwrite \
    --optimize-layout=false \
    --reference "$fixture_dir/ref.fa" \
    --vcf-reference-check \
    ${hard_call_args[@]+"${hard_call_args[@]}"}

  validate_row_count "$case_dir/roar/metadata.json" "$expected" || return 1
  validate_metadata_hard_calls "$case_dir/roar/metadata.json" "$expected" || return 1
  validate_ingest_report "$case_dir/roar/vcf_ingest_report.json" "$expected" || return 1

  # Exported bgzipped, not plain: `bcftools index` only accepts bgzf, and the
  # index check is what proves the ##contig lines are really there.
  "$EMPIROAR" --threads 1 convert \
    --to vcf \
    --input "$case_dir/roar" \
    --output "$case_dir/export.vcf.gz" \
    --working-dir "$case_dir/work" \
    --write-mode overwrite

  bash "$ORACLE_DIR/compare_with_bcftools.sh" \
    --bcftools "$BCFTOOLS" \
    --work "$case_dir/bcftools" \
    --export "$case_dir/export.vcf.gz" \
    --expected "$expected" \
    --fixture "$fixture" \
    --inputs "$fixture_dir/input.vcf.gz"
}

# The sharded-cohort contract: a glob of shards with one sample set and disjoint
# spans concatenates into a single dataset.
run_cohort_case() {
  local fixture_dir="$WORKDIR/fixtures/cohort"
  local case_dir="$WORKDIR/runs/cohort"
  local expected="$fixture_dir/expected.json"

  mkdir -p "$case_dir"
  echo
  echo "=== CASE cohort (3-shard glob) ==="

  "$EMPIROAR" --threads 1 convert \
    --from vcf \
    --vcf-glob "$fixture_dir/shards/*.vcf.gz" \
    --output "$case_dir/roar" \
    --working-dir "$case_dir/work" \
    --write-mode overwrite \
    --optimize-layout=false \
    --reference "$fixture_dir/ref.fa" \
    --vcf-reference-check

  validate_row_count "$case_dir/roar/metadata.json" "$expected" || return 1
  validate_ingest_report "$case_dir/roar/vcf_ingest_report.json" "$expected" || return 1

  "$EMPIROAR" --threads 1 convert \
    --to vcf \
    --input "$case_dir/roar" \
    --output "$case_dir/export.vcf.gz" \
    --working-dir "$case_dir/work" \
    --write-mode overwrite

  bash "$ORACLE_DIR/compare_with_bcftools.sh" \
    --bcftools "$BCFTOOLS" \
    --work "$case_dir/bcftools" \
    --export "$case_dir/export.vcf.gz" \
    --expected "$expected" \
    --fixture cohort \
    --inputs "$fixture_dir/shards/shard_chr1.vcf.gz" \
             "$fixture_dir/shards/shard_chr2.vcf.gz" \
             "$fixture_dir/shards/shard_chr3.vcf.gz"
}

# A cohort-level violation must be refused *before* any part file exists. A
# post-write failure would leave a half-written dataset that the next append
# would happily extend.
run_refusal_case() {
  local label="$1" glob="$2" pattern="$3"
  local case_dir="$WORKDIR/runs/refusals/$label"
  mkdir -p "$case_dir"
  echo
  echo "=== CASE refusal: $label ==="

  if "$EMPIROAR" --threads 1 convert \
      --from vcf \
      --vcf-glob "$glob" \
      --output "$case_dir/roar" \
      --working-dir "$case_dir/work" \
      --write-mode overwrite \
      --optimize-layout=false >"$case_dir/out.log" 2>&1; then
    echo "  expected a refusal, but the convert succeeded" >&2
    return 1
  fi
  if ! grep -qi -- "$pattern" "$case_dir/out.log"; then
    echo "  refused, but the message did not mention '$pattern' (see $case_dir/out.log)" >&2
    return 1
  fi
  # No parquet anywhere under the output: the refusal happened pre-write.
  if [[ -d "$case_dir/roar" ]] && find "$case_dir/roar" -name '*.parquet' -print -quit | grep -q .; then
    echo "  refused, but left part files behind under $case_dir/roar" >&2
    return 1
  fi
  echo "  refused pre-write, message mentions '$pattern', no part files written"
}

# VCF -> ROAR -> VCF -> ROAR. The second dataset must be indistinguishable from
# the first, which is what makes the export a faithful representation of what was
# stored rather than merely a readable file.
run_round_trip_case() {
  local fixture="$1"
  local first="$WORKDIR/runs/$fixture"
  local case_dir="$WORKDIR/runs/roundtrip/$fixture"
  mkdir -p "$case_dir"
  echo
  echo "=== CASE round trip: $fixture ==="

  "$EMPIROAR" --threads 1 convert \
    --from vcf \
    --vcf "$first/export.vcf.gz" \
    --output "$case_dir/roar" \
    --working-dir "$case_dir/work" \
    --write-mode overwrite \
    --optimize-layout=false

  local a b
  a="$(jq -c '{total_entity_count, sample_ids}' "$first/roar/metadata.json")"
  b="$(jq -c '{total_entity_count, sample_ids}' "$case_dir/roar/metadata.json")"
  if [[ "$a" != "$b" ]]; then
    echo "  metadata differs after a round trip:" >&2
    echo "    first:  $a" >&2
    echo "    second: $b" >&2
    return 1
  fi

  "$EMPIROAR" --threads 1 convert \
    --to vcf \
    --input "$case_dir/roar" \
    --output "$case_dir/export.vcf.gz" \
    --working-dir "$case_dir/work" \
    --write-mode overwrite

  "$BCFTOOLS" query -f '%CHROM\t%POS\t%REF\t%ALT[\t%GT]\n' "$first/export.vcf.gz" >"$case_dir/first.txt"
  "$BCFTOOLS" query -f '%CHROM\t%POS\t%REF\t%ALT[\t%GT]\n' "$case_dir/export.vcf.gz" >"$case_dir/second.txt"
  if ! diff -u "$case_dir/first.txt" "$case_dir/second.txt" >"$case_dir/roundtrip.diff"; then
    echo "  second export differs from the first (see $case_dir/roundtrip.diff)" >&2
    return 1
  fi
  echo "  round trip stable (sites, samples, and every GT identical)"
  echo "  NOTE: INFO, QUAL, FILTER, dosages, posteriors and the source VCF ID are"
  echo "        dropped by design; the ID is rewritten to chrom:pos:REF:ALT."
}

# --- drive --------------------------------------------------------------------

FAILURES=0
for fixture in snv indel missing_heavy multiallelic ds_only gp_only half_call ref_mismatch; do
  run_case "$fixture" || FAILURES=$((FAILURES + 1))
done

run_cohort_case || FAILURES=$((FAILURES + 1))

run_refusal_case bad_samples \
  "$WORKDIR/fixtures/cohort/bad_samples/*.vcf.gz" \
  "do not share a sample set" || FAILURES=$((FAILURES + 1))
run_refusal_case bad_overlap \
  "$WORKDIR/fixtures/cohort/bad_overlap/*.vcf.gz" \
  "shards overlap" || FAILURES=$((FAILURES + 1))
# A header declaring DS has no default rule.
run_refusal_case no_hard_call_rule \
  "$WORKDIR/fixtures/ds_only/input.vcf.gz" \
  "Choose how hard calls are made" || FAILURES=$((FAILURES + 1))

run_round_trip_case snv || FAILURES=$((FAILURES + 1))
run_round_trip_case multiallelic || FAILURES=$((FAILURES + 1))

echo
if [[ "$FAILURES" -eq 0 ]]; then
  echo "ALL ORACLE CASES PASSED"
  echo "Workspace retained at: $WORKDIR"
  exit 0
fi

echo "$FAILURES oracle case(s) FAILED (workspace: $WORKDIR)" >&2
exit 1

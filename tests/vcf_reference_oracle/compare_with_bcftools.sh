#!/usr/bin/env bash
# Compare an empiroar VCF export against bcftools reading the original input.
#
# The one trap this script exists to avoid: at a multiallelic site the input and
# the export do NOT have the same rows. empiroar splits every ALT into its own
# ROAR row (bcftools `norm -m-any` semantics), so the input is always normalised
# with `bcftools norm -m-any` before either side is read. Comparing against
# un-normalised input false-fails a correct export -- the VCF analogue of the
# PLINK oracle's `--make-bed` warning.
#
# What is compared, and what each check proves:
#
#   index    `bcftools index` succeeds on the export      -> the ##contig lines are real
#   samples  `bcftools query -l` matches the input        -> sample set and order survive
#   stats    `bcftools stats` record count                -> the split produced the expected rows
#   sites    CHROM/POS/REF/ALT vs normalised input        -> site-level split agrees with bcftools
#   gt       per-sample GT vs normalised input            -> only for GT-sourced fixtures
#   actual   per-sample GT vs expected.json               -> for DS/GP/half-call/multiallelic folds
#   counts   AC/AN via `+fill-tags` on both sides         -> allele counts agree
#
# `gt` and `counts` are skipped for a fixture whose expected.json says
# "gt_diffable": false, because those are exactly the fixtures whose input
# spelling differs from the export by design (no GT at all; a half-call that
# becomes a no-call; a haploid call that collapses to a homozygote). Those get
# the stricter `actual` check against hand-derived expectations instead.
set -euo pipefail

BCFTOOLS=""
WORK=""
EXPORT=""
EXPECTED=""
FIXTURE=""
INPUTS=()

usage() {
  echo "Usage: $0 --bcftools PATH --work DIR --export VCF --expected JSON --fixture NAME --inputs A [B ...]" >&2
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bcftools) BCFTOOLS="$2"; shift 2 ;;
    --work) WORK="$2"; shift 2 ;;
    --export) EXPORT="$2"; shift 2 ;;
    --expected) EXPECTED="$2"; shift 2 ;;
    --fixture) FIXTURE="$2"; shift 2 ;;
    --inputs)
      shift
      while [[ $# -gt 0 && "$1" != --* ]]; do INPUTS+=("$1"); shift; done
      ;;
    *) usage ;;
  esac
done

[[ -n "$BCFTOOLS" && -n "$WORK" && -n "$EXPORT" && -n "$EXPECTED" && -n "$FIXTURE" ]] || usage
[[ ${#INPUTS[@]} -gt 0 ]] || usage

mkdir -p "$WORK"
ERRORS=0
note_error() { echo "  - $1" >&2; ERRORS=$((ERRORS + 1)); }
note_skip()  { echo "  ~ SKIPPED: $1" >&2; }

GT_DIFFABLE="$(jq -r '.gt_diffable' "$EXPECTED")"
EXPECTED_ROWS="$(jq -r '.rows' "$EXPECTED")"

# --- normalise both sides ----------------------------------------------------

# A glob fixture has several input shards; concat them into the one stream the
# export represents. `-a` (allow overlaps) is deliberately NOT passed: the shards
# are required to be disjoint, so an overlap should fail here too.
NORM_IN="$WORK/input_norm.vcf.gz"
if [[ ${#INPUTS[@]} -eq 1 ]]; then
  "$BCFTOOLS" norm -m-any -Oz -o "$NORM_IN" "${INPUTS[0]}" 2>"$WORK/norm.log"
else
  "$BCFTOOLS" concat -Ou "${INPUTS[@]}" 2>"$WORK/concat.log" \
    | "$BCFTOOLS" norm -m-any -Oz -o "$NORM_IN" 2>"$WORK/norm.log"
fi
"$BCFTOOLS" index -f "$NORM_IN"

# --- index: the check that proves ##contig lines were written ----------------

if "$BCFTOOLS" index -f "$EXPORT" >"$WORK/index.log" 2>&1; then
  echo "  bcftools index OK (##contig lines present and consistent)"
else
  note_error "bcftools index failed on the export (see $WORK/index.log)"
fi

# --- samples ------------------------------------------------------------------

"$BCFTOOLS" query -l "$NORM_IN" >"$WORK/samples_in.txt"
"$BCFTOOLS" query -l "$EXPORT" >"$WORK/samples_out.txt"
if diff -u "$WORK/samples_in.txt" "$WORK/samples_out.txt" >"$WORK/samples.diff"; then
  echo "  sample list OK ($(wc -l <"$WORK/samples_out.txt" | tr -d ' ') samples, order preserved)"
else
  note_error "sample list differs (see $WORK/samples.diff)"
fi

# --- stats: record count ------------------------------------------------------

"$BCFTOOLS" stats "$EXPORT" >"$WORK/stats.txt"
GOT_ROWS="$(awk -F'\t' '/^SN/ && $3 == "number of records:" { print $4; exit }' "$WORK/stats.txt")"
if [[ "$GOT_ROWS" != "$EXPECTED_ROWS" ]]; then
  note_error "bcftools stats: $GOT_ROWS records, expected $EXPECTED_ROWS"
else
  echo "  bcftools stats OK ($GOT_ROWS records)"
fi

# --- sites: CHROM/POS/REF/ALT -------------------------------------------------

"$BCFTOOLS" query -f '%CHROM\t%POS\t%REF\t%ALT\n' "$NORM_IN" >"$WORK/sites_in.txt"
"$BCFTOOLS" query -f '%CHROM\t%POS\t%REF\t%ALT\n' "$EXPORT" >"$WORK/sites_out.txt"
if diff -u "$WORK/sites_in.txt" "$WORK/sites_out.txt" >"$WORK/sites.diff"; then
  echo "  sites OK ($(wc -l <"$WORK/sites_out.txt" | tr -d ' ') rows match normalised input)"
else
  note_error "sites differ from normalised input (see $WORK/sites.diff)"
fi

# --- GT canonicalisation ------------------------------------------------------

# empiroar always emits unphased, allele-sorted, diploid GT. Reduce the input to
# the same normal form before diffing: drop phasing, sort the two alleles, and
# collapse a half-call to a no-call (`--vcf-half-call missing`, the default).
# Nothing here can turn a real call into a different real call, so a genuine
# genotype disagreement still shows up.
canonicalise_gt() {
  awk -F'\t' 'BEGIN { OFS = "\t" }
    {
      for (i = 5; i <= NF; i++) {
        gsub(/\|/, "/", $i)
        n = split($i, a, "/")
        if (n == 1) { $i = a[1] "/" a[1] }                 # haploid: collapse
        else if (a[1] == "." || a[2] == ".") { $i = "./." } # half-call: no-call
        else if (a[1] > a[2]) { $i = a[2] "/" a[1] }        # sort alleles
        else { $i = a[1] "/" a[2] }
      }
      print
    }'
}

if [[ "$GT_DIFFABLE" == "true" ]]; then
  "$BCFTOOLS" query -f '%CHROM\t%POS\t%REF\t%ALT[\t%GT]\n' "$NORM_IN" \
    | canonicalise_gt >"$WORK/gt_in.txt"
  "$BCFTOOLS" query -f '%CHROM\t%POS\t%REF\t%ALT[\t%GT]\n' "$EXPORT" \
    | canonicalise_gt >"$WORK/gt_out.txt"
  if diff -u "$WORK/gt_in.txt" "$WORK/gt_out.txt" >"$WORK/gt.diff"; then
    echo "  per-sample GT OK (matches normalised input)"
  else
    note_error "per-sample GT differs from normalised input (see $WORK/gt.diff)"
  fi
else
  echo "  per-sample GT vs input skipped by design (gt_diffable=false)"
fi

# --- expected genotypes -------------------------------------------------------

# For the fixtures the input cannot answer for -- no GT at all, or a spelling
# that changes by policy -- the expectation is hand-derived in expected.json and
# read back here through bcftools, which also proves the export parses.
if jq -e '.genotypes' "$EXPECTED" >/dev/null 2>&1; then
  jq -r '[.sites, .genotypes] | transpose[]
         | (.[0] | "\(.chrom)\t\(.pos)\t\(.ref)\t\(.alt)") + "\t" + (.[1] | join("\t"))' \
    "$EXPECTED" >"$WORK/expected_gt.txt"
  "$BCFTOOLS" query -f '%CHROM\t%POS\t%REF\t%ALT[\t%GT]\n' "$EXPORT" >"$WORK/actual_gt.txt"
  if diff -u "$WORK/expected_gt.txt" "$WORK/actual_gt.txt" >"$WORK/expected_gt.diff"; then
    echo "  per-sample GT OK (matches expected.json)"
  else
    note_error "per-sample GT differs from expected.json (see $WORK/expected_gt.diff)"
  fi
fi

# --- allele counts ------------------------------------------------------------

# `+fill-tags` is a plugin, so it depends on a working BCFTOOLS_PLUGINS. When it
# is unavailable the check is reported as skipped rather than quietly dropped --
# a silent skip reads as a pass.
if [[ "$GT_DIFFABLE" == "true" ]]; then
  if "$BCFTOOLS" plugin -l 2>/dev/null | grep -q 'fill-tags'; then
    for side in in out; do
      src="$NORM_IN"; [[ "$side" == "out" ]] && src="$EXPORT"
      "$BCFTOOLS" +fill-tags "$src" -Ou -- -t AN,AC 2>"$WORK/fill_$side.log" \
        | "$BCFTOOLS" query -f '%CHROM\t%POS\t%REF\t%ALT\t%AC\t%AN\n' >"$WORK/counts_$side.txt"
    done
    if diff -u "$WORK/counts_in.txt" "$WORK/counts_out.txt" >"$WORK/counts.diff"; then
      echo "  AC/AN OK (bcftools +fill-tags agrees on both sides)"
    else
      note_error "AC/AN differ (see $WORK/counts.diff)"
    fi
  else
    note_skip "bcftools +fill-tags unavailable; AC/AN not compared (set BCFTOOLS_PLUGINS)"
  fi
else
  echo "  AC/AN vs input skipped by design (gt_diffable=false)"
fi

if [[ "$ERRORS" -gt 0 ]]; then
  echo "bcftools oracle comparison FAILED for $FIXTURE ($ERRORS issue(s))" >&2
  exit 1
fi

echo "bcftools oracle comparison OK for $FIXTURE"

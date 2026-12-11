#!/usr/bin/env bash
# Generate synthetic VCF fixtures + FASTA + expected JSON for the bcftools oracle.
#
# Bash and perl only. `bgzip`/`tabix` are used when present to also emit
# `input.vcf.gz` + `.tbi`; they ship with htslib alongside bcftools, so the
# oracle driver always has them, and fixture generation stays useful without
# htslib installed (the empiroar ingest reads plain `.vcf` too).
#
# Every fixture's reference is "ACGT" repeated, so the base at 1-based position
# `p` is `"ACGT"[(p - 1) % 4]`. Every REF allele below was derived from that
# rule; if you add a variant, derive it the same way or `--vcf-reference-check`
# will (correctly) report a mismatch.
set -euo pipefail

OUT="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/fixtures}"

SAMPLES=(sample_0 sample_1 sample_2 sample_3 sample_4 sample_5 sample_6 sample_7)
REF_UNIT="ACGT"
REF_REPEATS=10
REF_LEN=$((${#REF_UNIT} * REF_REPEATS))

# --- reference ---------------------------------------------------------------

# Write a single-line-per-contig FASTA plus the `.fai` empiroar and bcftools
# both need. Hand-written rather than `samtools faidx` so fixture generation
# needs no htslib: the offsets are trivial for a one-line-per-record FASTA.
write_fasta() {
  local dir="$1"; shift
  local seq="" i
  for ((i = 0; i < REF_REPEATS; i++)); do seq+="$REF_UNIT"; done

  : >"$dir/ref.fa"
  : >"$dir/ref.fa.fai"
  local offset=0 chrom
  for chrom in "$@"; do
    printf '>%s\n%s\n' "$chrom" "$seq" >>"$dir/ref.fa"
    # name, length, byte offset of the first base, bases per line, bytes per line
    printf '%s\t%d\t%d\t%d\t%d\n' \
      "$chrom" "$REF_LEN" $((offset + ${#chrom} + 2)) "$REF_LEN" $((REF_LEN + 1)) \
      >>"$dir/ref.fa.fai"
    offset=$((offset + ${#chrom} + 2 + REF_LEN + 1))
  done
}

# --- VCF text ----------------------------------------------------------------

# Header for a fixture. `##contig` lines are declared so bcftools can index the
# *input* without a reference, and so `bcftools norm` never has to guess.
write_vcf_header() {
  local path="$1" format_keys="$2"; shift 2
  {
    printf '##fileformat=VCFv4.2\n'
    printf '##reference=ref.fa\n'
    local chrom
    for chrom in "$@"; do
      printf '##contig=<ID=%s,length=%d>\n' "$chrom" "$REF_LEN"
    done
    case ",$format_keys," in
      *,GT,*) printf '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n' ;;
    esac
    case ",$format_keys," in
      *,DS,*) printf '##FORMAT=<ID=DS,Number=1,Type=Float,Description="Alternate allele dosage">\n' ;;
    esac
    case ",$format_keys," in
      *,GP,*) printf '##FORMAT=<ID=GP,Number=G,Type=Float,Description="Genotype posterior probabilities">\n' ;;
    esac
    printf '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t%s\n' \
      "$(IFS=$'\t'; echo "${SAMPLES[*]}")"
  } >"$path"
}

# One data line. Sample values are passed already formatted for `format_keys`.
write_vcf_record() {
  local path="$1" chrom="$2" pos="$3" ref="$4" alt="$5" format_keys="$6"; shift 6
  printf '%s\t%s\t.\t%s\t%s\t.\tPASS\t.\t%s\t%s\n' \
    "$chrom" "$pos" "$ref" "$alt" "$format_keys" \
    "$(IFS=$'\t'; echo "$*")" >>"$path"
}

# bgzip + tabix when htslib is on PATH. The oracle driver requires them; a bare
# fixture regeneration does not.
compress_and_index() {
  local vcf="$1"
  command -v bgzip >/dev/null 2>&1 || return 0
  command -v tabix >/dev/null 2>&1 || return 0
  bgzip -f -c "$vcf" >"$vcf.gz"
  tabix -f -p vcf "$vcf.gz"
}

new_fixture() {
  local name="$1"
  local dir="$OUT/$name"
  rm -rf "$dir"
  mkdir -p "$dir"
  printf '%s' "$dir"
}

# --- fixtures ----------------------------------------------------------------

# Four biallelic SNVs, calls from GT. The one fixture whose per-sample GT can be
# diffed straight against `bcftools query` on the input: every genotype is
# diploid, unphased-or-phased, and references only allele 0 and allele 1.
fixture_snv() {
  local dir; dir="$(new_fixture snv)"
  write_fasta "$dir" chr1
  write_vcf_header "$dir/input.vcf" GT chr1
  write_vcf_record "$dir/input.vcf" chr1 2  C T  GT 0/0 0/1 1/1 ./. '0|1' 0/1 0/0 1/1
  write_vcf_record "$dir/input.vcf" chr1 5  A G  GT 0/1 0/1 0/0 1/1 0/1 ./. 1/1 0/0
  write_vcf_record "$dir/input.vcf" chr1 10 C A  GT 1/1 0/0 0/1 0/1 0/0 1/1 ./. 0/1
  write_vcf_record "$dir/input.vcf" chr1 13 A T  GT 0/0 0/0 0/0 0/1 0/1 0/1 1/1 1/1
  compress_and_index "$dir/input.vcf"
  cat >"$dir/expected.json" <<'JSON'
{
  "fixture": "snv",
  "comment": "Biallelic SNVs from GT. GT-diffable against bcftools on the input.",
  "gt_diffable": true,
  "rows": 4,
  "report": { "rows": 4 },
  "hard_calls": { "rule": "file", "field": "GT" },
  "reference_check": { "reference_checked": 4, "reference_mismatched": 0, "reference_unavailable": 0 }
}
JSON
}

# A deletion and an insertion, both already left-aligned against the reference so
# `bcftools norm` has nothing to shift. Confirms REF/ALT strings survive ingest
# and export unchanged, which the `chrom:pos:REF:ALT` id rewrite depends on.
fixture_indel() {
  local dir; dir="$(new_fixture indel)"
  write_fasta "$dir" chr1
  write_vcf_header "$dir/input.vcf" GT chr1
  write_vcf_record "$dir/input.vcf" chr1 9  AC A   GT 0/0 0/1 1/1 ./. 0/1 0/1 0/0 1/1
  write_vcf_record "$dir/input.vcf" chr1 21 A  AGG GT 0/1 0/0 0/1 1/1 ./. 0/0 0/1 0/1
  compress_and_index "$dir/input.vcf"
  cat >"$dir/expected.json" <<'JSON'
{
  "fixture": "indel",
  "comment": "One deletion, one insertion; both already left-aligned.",
  "gt_diffable": true,
  "rows": 2,
  "report": { "rows": 2 },
  "hard_calls": { "rule": "file", "field": "GT" },
  "reference_check": { "reference_checked": 2, "reference_mismatched": 0, "reference_unavailable": 0 }
}
JSON
}

# Three variants that are almost entirely missing, including one with no call at
# all. AN=0 is the edge case a naive allele-frequency pass divides by.
fixture_missing_heavy() {
  local dir; dir="$(new_fixture missing_heavy)"
  write_fasta "$dir" chr1
  write_vcf_header "$dir/input.vcf" GT chr1
  write_vcf_record "$dir/input.vcf" chr1 2  C T GT 0/0 ./. ./. ./. ./. ./. ./. 0/1
  write_vcf_record "$dir/input.vcf" chr1 5  A G GT ./. ./. ./. ./. ./. ./. ./. ./.
  write_vcf_record "$dir/input.vcf" chr1 10 C A GT 1/1 ./. 0/1 ./. 0/0 ./. ./. ./.
  compress_and_index "$dir/input.vcf"
  cat >"$dir/expected.json" <<'JSON'
{
  "fixture": "missing_heavy",
  "comment": "Mostly no-calls, including one variant with AN=0.",
  "gt_diffable": true,
  "rows": 3,
  "report": { "rows": 3 },
  "hard_calls": { "rule": "file", "field": "GT" },
  "reference_check": { "reference_checked": 3, "reference_mismatched": 0, "reference_unavailable": 0 }
}
JSON
}

# One 3-ALT record. `genotypes` below is the hand-derived fold-to-REF expectation
# per emitted row, NOT read back from bcftools: `bcftools norm -m-any` is trusted
# here for the site-level split (3 rows, one per ALT) and not for how it spells a
# folded non-target allele, which has varied across releases.
fixture_multiallelic() {
  local dir; dir="$(new_fixture multiallelic)"
  write_fasta "$dir" chr1
  write_vcf_header "$dir/input.vcf" GT chr1
  write_vcf_record "$dir/input.vcf" chr1 6 C A,G,T GT 0/0 0/1 0/2 0/3 1/2 2/3 3/3 ./.
  compress_and_index "$dir/input.vcf"
  cat >"$dir/expected.json" <<'JSON'
{
  "fixture": "multiallelic",
  "comment": "One 3-ALT site splits into 3 rows; other ALTs fold to REF.",
  "gt_diffable": false,
  "rows": 3,
  "report": { "rows": 3 },
  "hard_calls": { "rule": "file", "field": "GT" },
  "reference_check": { "reference_checked": 3, "reference_mismatched": 0, "reference_unavailable": 0 },
  "sites": [
    { "chrom": "chr1", "pos": 6, "ref": "C", "alt": "A" },
    { "chrom": "chr1", "pos": 6, "ref": "C", "alt": "G" },
    { "chrom": "chr1", "pos": 6, "ref": "C", "alt": "T" }
  ],
  "genotypes": [
    ["0/0", "0/1", "0/0", "0/0", "0/1", "0/0", "0/0", "./."],
    ["0/0", "0/0", "0/1", "0/0", "0/1", "0/1", "0/0", "./."],
    ["0/0", "0/0", "0/0", "0/1", "0/0", "0/1", "1/1", "./."]
  ]
}
JSON
}

# DS with no GT, sitting exactly on the shared window edges and outside [0, 2].
# `--hard-calls dosage --hard-call-max-dosage-distance 0.5`: het when
# 0.5 <= DS <= 1.5, else hom-ref when DS <= 0.5, else hom-alt when DS >= 1.5;
# anything outside [0, 2] is missing.
fixture_ds_only() {
  local dir; dir="$(new_fixture ds_only)"
  write_fasta "$dir" chr1
  write_vcf_header "$dir/input.vcf" DS chr1
  write_vcf_record "$dir/input.vcf" chr1 2  C T DS 0.0 0.49 0.5 1.0 1.5 1.51 2.0 2.5
  write_vcf_record "$dir/input.vcf" chr1 5  A G DS 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0
  write_vcf_record "$dir/input.vcf" chr1 13 A T DS . 0.0 2.0 -0.5 1.0 0.2 1.8 0.6
  compress_and_index "$dir/input.vcf"
  cat >"$dir/expected.json" <<'JSON'
{
  "fixture": "ds_only",
  "comment": "Dosage hard calls at distance 0.5: both shared edges and out of range.",
  "gt_diffable": false,
  "rows": 3,
  "convert_args": ["--hard-calls", "dosage", "--hard-call-max-dosage-distance", "0.5"],
  "report": { "rows": 3 },
  "hard_calls": { "rule": "dosage", "max_dosage_distance": 0.5, "field": "DS" },
  "reference_check": { "reference_checked": 3, "reference_mismatched": 0, "reference_unavailable": 0 },
  "sites": [
    { "chrom": "chr1", "pos": 2,  "ref": "C", "alt": "T" },
    { "chrom": "chr1", "pos": 5,  "ref": "A", "alt": "G" },
    { "chrom": "chr1", "pos": 13, "ref": "A", "alt": "T" }
  ],
  "genotypes": [
    ["0/0", "0/0", "0/1", "0/1", "0/1", "1/1", "1/1", "./."],
    ["0/1", "0/1", "0/1", "0/1", "0/1", "0/1", "0/1", "0/1"],
    ["./.", "0/0", "1/1", "./.", "0/1", "0/0", "1/1", "0/1"]
  ]
}
JSON
}

# GP with no GT, around the 0.9 posterior floor of `--hard-calls probability`:
# a flat posterior becomes missing rather than a confident hom-ref that is
# indistinguishable downstream from a real call.
fixture_gp_only() {
  local dir; dir="$(new_fixture gp_only)"
  write_fasta "$dir" chr1
  write_vcf_header "$dir/input.vcf" GP chr1
  write_vcf_record "$dir/input.vcf" chr1 2 C T GP \
    0.95,0.04,0.01 0.02,0.95,0.03 0.01,0.04,0.95 0.34,0.33,0.33 \
    0.90,0.05,0.05 0.89,0.06,0.05 0.45,0.45,0.10 .,.,.
  write_vcf_record "$dir/input.vcf" chr1 5 A G GP \
    0.0,1.0,0.0 0.0,1.0,0.0 0.0,1.0,0.0 0.0,1.0,0.0 \
    0.0,1.0,0.0 0.0,1.0,0.0 0.0,1.0,0.0 0.0,1.0,0.0
  compress_and_index "$dir/input.vcf"
  cat >"$dir/expected.json" <<'JSON'
{
  "fixture": "gp_only",
  "comment": "Posterior argmax around the 0.9 floor; a flat posterior is missing.",
  "gt_diffable": false,
  "rows": 2,
  "convert_args": ["--hard-calls", "probability"],
  "report": { "rows": 2 },
  "hard_calls": { "rule": "probability", "min_probability": 0.9, "field": "GP" },
  "reference_check": { "reference_checked": 2, "reference_mismatched": 0, "reference_unavailable": 0 },
  "sites": [
    { "chrom": "chr1", "pos": 2, "ref": "C", "alt": "T" },
    { "chrom": "chr1", "pos": 5, "ref": "A", "alt": "G" }
  ],
  "genotypes": [
    ["0/0", "0/1", "1/1", "./.", "0/0", "./.", "./.", "./."],
    ["0/1", "0/1", "0/1", "0/1", "0/1", "0/1", "0/1", "0/1"]
  ]
}
JSON
}

# Half-calls and haploid calls under the defaults: `--vcf-half-call missing`
# makes `./1` a no-call, `--vcf-ploidy collapse` reads haploid `1` as `1/1`.
# Not GT-diffable: those are exactly the spellings that differ from the input.
fixture_half_call() {
  local dir; dir="$(new_fixture half_call)"
  write_fasta "$dir" chr1
  write_vcf_header "$dir/input.vcf" GT chr1
  write_vcf_record "$dir/input.vcf" chr1 2 C T GT ./1 1/. 1 0 0/1 ./. 1/1 0/0
  write_vcf_record "$dir/input.vcf" chr1 5 A G GT 0/0 0/1 1/1 0/1 0/0 1/1 0/1 ./.
  compress_and_index "$dir/input.vcf"
  cat >"$dir/expected.json" <<'JSON'
{
  "fixture": "half_call",
  "comment": "Half-calls become missing; haploid calls collapse to the homozygote.",
  "gt_diffable": false,
  "why_not_gt_diffable": "AC/AN must differ: bcftools counts the known allele of a half-call, empiroar makes the whole sample missing.",
  "rows": 2,
  "report": { "rows": 2 },
  "hard_calls": { "rule": "file", "field": "GT" },
  "reference_check": { "reference_checked": 2, "reference_mismatched": 0, "reference_unavailable": 0 },
  "sites": [
    { "chrom": "chr1", "pos": 2, "ref": "C", "alt": "T" },
    { "chrom": "chr1", "pos": 5, "ref": "A", "alt": "G" }
  ],
  "genotypes": [
    ["./.", "./.", "1/1", "0/0", "0/1", "./.", "1/1", "0/0"],
    ["0/0", "0/1", "1/1", "0/1", "0/0", "1/1", "0/1", "./."]
  ]
}
JSON
}

# One REF deliberately wrong (chr1:5 is A, declared G) to prove
# `--vcf-reference-check` tallies a disagreement without dropping the row.
fixture_ref_mismatch() {
  local dir; dir="$(new_fixture ref_mismatch)"
  write_fasta "$dir" chr1
  write_vcf_header "$dir/input.vcf" GT chr1
  write_vcf_record "$dir/input.vcf" chr1 2 C T GT 0/0 0/1 1/1 ./. 0/1 0/1 0/0 1/1
  write_vcf_record "$dir/input.vcf" chr1 5 G T GT 0/0 0/1 1/1 ./. 0/1 0/1 0/0 1/1
  compress_and_index "$dir/input.vcf"
  cat >"$dir/expected.json" <<'JSON'
{
  "fixture": "ref_mismatch",
  "comment": "chr1:5 declares REF=G where the FASTA has A. Reported, never dropped.",
  "gt_diffable": true,
  "rows": 2,
  "report": { "rows": 2 },
  "hard_calls": { "rule": "file", "field": "GT" },
  "reference_check": { "reference_checked": 2, "reference_mismatched": 1, "reference_unavailable": 0 }
}
JSON
}

# Three shards of one cohort: identical sample sets, disjoint chromosomes,
# concatenating into a single dataset via `--vcf-glob`. Plus two shards that must
# be REFUSED before anything is written -- a different sample set, and a span
# overlapping shard_chr1.
fixture_cohort() {
  local dir; dir="$(new_fixture cohort)"
  write_fasta "$dir" chr1 chr2 chr3
  mkdir -p "$dir/shards" "$dir/bad_samples" "$dir/bad_overlap"

  write_vcf_header "$dir/shards/shard_chr1.vcf" GT chr1 chr2 chr3
  write_vcf_record "$dir/shards/shard_chr1.vcf" chr1 2 C T GT 0/0 0/1 1/1 ./. 0/1 0/1 0/0 1/1
  write_vcf_record "$dir/shards/shard_chr1.vcf" chr1 5 A G GT 0/1 0/1 0/0 1/1 0/1 ./. 1/1 0/0
  compress_and_index "$dir/shards/shard_chr1.vcf"

  write_vcf_header "$dir/shards/shard_chr2.vcf" GT chr1 chr2 chr3
  write_vcf_record "$dir/shards/shard_chr2.vcf" chr2 3 G A GT 1/1 0/0 0/1 0/1 0/0 1/1 ./. 0/1
  write_vcf_record "$dir/shards/shard_chr2.vcf" chr2 7 G C GT 0/0 0/0 0/1 0/1 0/1 1/1 1/1 ./.
  compress_and_index "$dir/shards/shard_chr2.vcf"

  write_vcf_header "$dir/shards/shard_chr3.vcf" GT chr1 chr2 chr3
  write_vcf_record "$dir/shards/shard_chr3.vcf" chr3 11 G T GT 0/1 1/1 0/0 ./. 0/1 0/0 1/1 0/1
  compress_and_index "$dir/shards/shard_chr3.vcf"

  # Same positions as shard_chr1, one sample renamed: must be refused for the
  # sample set, not for the overlap, so it lives in its own directory.
  {
    printf '##fileformat=VCFv4.2\n##contig=<ID=chr9,length=%d>\n' "$REF_LEN"
    printf '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
    printf '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT'
    printf '\tsample_0\tsample_1\tsample_2\tsample_3\tsample_4\tsample_5\tsample_6\tINTRUDER\n'
    printf 'chr9\t2\t.\tC\tT\t.\tPASS\t.\tGT\t0/0\t0/1\t1/1\t./.\t0/1\t0/1\t0/0\t1/1\n'
  } >"$dir/bad_samples/shard_chr9.vcf"
  cp "$dir/shards/shard_chr1.vcf" "$dir/bad_samples/shard_chr1.vcf"
  compress_and_index "$dir/bad_samples/shard_chr1.vcf"
  compress_and_index "$dir/bad_samples/shard_chr9.vcf"

  # chr1:3 sits inside shard_chr1's [2, 5] span: ambiguous ordinal space.
  cp "$dir/shards/shard_chr1.vcf" "$dir/bad_overlap/shard_chr1.vcf"
  write_vcf_header "$dir/bad_overlap/shard_dup.vcf" GT chr1 chr2 chr3
  write_vcf_record "$dir/bad_overlap/shard_dup.vcf" chr1 3 G A GT 0/0 0/1 1/1 ./. 0/1 0/1 0/0 1/1
  compress_and_index "$dir/bad_overlap/shard_chr1.vcf"
  compress_and_index "$dir/bad_overlap/shard_dup.vcf"

  cat >"$dir/expected.json" <<'JSON'
{
  "fixture": "cohort",
  "comment": "Three shards, one cohort, disjoint chromosomes; plus two refusals.",
  "gt_diffable": true,
  "rows": 5,
  "report": { "rows": 5 },
  "hard_calls": { "rule": "file", "field": "GT" },
  "reference_check": { "reference_checked": 5, "reference_mismatched": 0, "reference_unavailable": 0 }
}
JSON
}

mkdir -p "$OUT"
fixture_snv
fixture_indel
fixture_missing_heavy
fixture_multiallelic
fixture_ds_only
fixture_gp_only
fixture_half_call
fixture_ref_mismatch
fixture_cohort

if ! command -v bgzip >/dev/null 2>&1 || ! command -v tabix >/dev/null 2>&1; then
  echo "NOTE: bgzip/tabix not on PATH -- wrote plain .vcf only (no .vcf.gz/.tbi)." >&2
fi
echo "Wrote fixtures under $OUT"

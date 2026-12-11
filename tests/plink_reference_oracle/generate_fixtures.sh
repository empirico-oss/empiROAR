#!/usr/bin/env bash
# Generate synthetic PLINK + FASTA fixtures (no Python dependency).
set -euo pipefail

OUT="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/fixtures}"
mkdir -p "$OUT/snv" "$OUT/indel"

write_fasta() {
  local dir="$1" chrom="$2" seq="$3"
  printf '>%s\n%s\n' "$chrom" "$seq" >"$dir/ref.fa"
  local len=${#seq}
  printf '%s\t%d\t3\t%d\t%d\n' "$chrom" "$len" "$len" $((len + 1)) >"$dir/ref.fa.fai"
}

write_fam() {
  local path="$1"
  : >"$path"
  for i in $(seq 0 7); do
    printf '0\tsample_%d\t0\t0\t0\t-9\n' "$i" >>"$path"
  done
}

# pattern: 3 het, 3 hom A1, 1 hom A2, 1 missing (8 samples)
write_bed_variants() {
  local path="$1" variant_count="$2"
  perl - "$path" "$variant_count" <<'PERL'
use strict;
use warnings;
my ($path, $nvars) = @ARGV;
my $samples = 8;
my $bpv = int(($samples + 3) / 4);
open my $fh, '>', $path or die $!;
print {$fh} pack('C*', 0x6c, 0x1b, 0x01);
sub set_code {
  my ($bytes, $idx, $code) = @_;
  my $bi = int($idx / 4);
  my $bo = ($idx % 4) * 2;
  $bytes->[$bi] = ($bytes->[$bi] & ~(0x3 << $bo)) | ($code << $bo);
}
for my $v (0 .. $nvars - 1) {
  my @bytes = (0xFF) x $bpv;
  set_code(\@bytes, $_, 0b10) for 0 .. 2;
  set_code(\@bytes, $_, 0b00) for 3 .. 5;
  set_code(\@bytes, 6, 0b11);
  set_code(\@bytes, 7, 0b01);
  print {$fh} pack('C*', @bytes);
}
close $fh;
PERL
}

write_snv() {
  local dir="$OUT/snv"
  write_fasta "$dir" "1" "ACGTACGTACGTACGTACGT"
  write_fam "$dir/input.fam"
  cat >"$dir/input.bim" <<'BIM'
1	1:2:T:C	0	2	T	C
1	1:5:A:G	0	5	A	G
1	1:7:T:G	0	7	T	G
1	1:3:C:A	0	3	C	A
1	1:4:A:T	0	4	A	T
1	1:6:A:G	0	6	A	G
BIM
  write_bed_variants "$dir/input.bed" 6
  cat >"$dir/expected.json" <<'JSON'
{
  "fixture": "snv",
  "with_reference": {
    "total_kept": 3,
    "total_skipped": 3,
    "kept_by_status": { "Aligned": 2, "Swapped": 1 },
    "skip_counts": { "Mismatch": 2, "Ambiguous": 1 },
    "kept_positions": [2, 5, 7]
  },
  "without_reference": {
    "total_kept": 6,
    "kept_positions": [2, 5, 7, 3, 4, 6]
  }
}
JSON
}

write_multiallelic() {
  local dir="$OUT/multiallelic"
  mkdir -p "$dir"
  write_fasta "$dir" "1" "ACGTACGTACGTACGTACGT"
  write_fam "$dir/input.fam"
  printf '1\t1:6:A,C:G\t0\t6\tA,C\tG\n' >"$dir/input.bim"
  write_bed_variants "$dir/input.bed" 1
  cat >"$dir/expected.json" <<'JSON'
{
  "fixture": "multiallelic",
  "with_reference": {
    "total_kept": 0,
    "total_skipped": 1,
    "kept_by_status": {},
    "skip_counts": { "Multiallelic": 1 },
    "kept_positions": []
  }
}
JSON
}

write_indel() {
  local dir="$OUT/indel"
  write_fasta "$dir" "1" "ACGTACGTTGACCCCCCCCC"
  write_fam "$dir/input.fam"
  printf '1\tv_indel:10:GA:G\t0\t10\tGA\tG\n' >"$dir/input.bim"
  write_bed_variants "$dir/input.bed" 1
  cat >"$dir/expected.json" <<'JSON'
{
  "fixture": "indel",
  "with_reference": {
    "total_kept": 1,
    "total_skipped": 0,
    "kept_by_status": { "Aligned": 1 },
    "skip_counts": {},
    "kept_positions": [10]
  }
}
JSON
}

write_snv
write_multiallelic
write_indel
echo "Wrote fixtures under $OUT"

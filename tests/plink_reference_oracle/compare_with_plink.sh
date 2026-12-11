#!/usr/bin/env bash
# Compare exported PLINK to original input (kept variants) without PLINK --make-bed reordering.
set -euo pipefail

PLINK=""
WORK=""
ORIGINAL=""
EXPORTED=""
KEPT_POSITIONS=()

usage() {
  echo "Usage: $0 --plink PATH --work DIR --original-prefix P --exported-prefix P --kept-positions 2 5 7" >&2
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --plink) PLINK="$2"; shift 2 ;;
    --work) WORK="$2"; shift 2 ;;
    --original-prefix) ORIGINAL="$2"; shift 2 ;;
    --exported-prefix) EXPORTED="$2"; shift 2 ;;
    --kept-positions)
      shift
      while [[ $# -gt 0 && "$1" != --* ]]; do
        KEPT_POSITIONS+=("$1")
        shift
      done
      ;;
    *) usage ;;
  esac
done

[[ -n "$PLINK" && -n "$WORK" && -n "$ORIGINAL" && -n "$EXPORTED" && ${#KEPT_POSITIONS[@]} -gt 0 ]] || usage

mkdir -p "$WORK"
ERRORS=0

note_error() {
  echo "  - $1" >&2
  ERRORS=$((ERRORS + 1))
}

# BIM A1/A2 must match original input (PLINK export round-trip contract)
while IFS=$'\t' read -r _ _ _ pos oa1 oa2; do
  for kp in "${KEPT_POSITIONS[@]}"; do
    [[ "$pos" == "$kp" ]] || continue
    line="$(awk -F'\t' -v p="$pos" '$4 == p {print; exit}' "$EXPORTED.bim")"
    if [[ -z "$line" ]]; then
      note_error "exported BIM missing pos $pos"
      continue
    fi
    IFS=$'\t' read -r _ _ _ _ ea1 ea2 <<<"$line"
    if [[ "$oa1" != "$ea1" || "$oa2" != "$ea2" ]]; then
      note_error "pos $pos A1/A2: input $oa1/$oa2 exported $ea1/$ea2"
    fi
  done
done <"$ORIGINAL.bim"

# BED: extract kept variant blocks from input in exported sort order (by BP)
SORTED_KEPT="$(printf '%s\n' "${KEPT_POSITIONS[@]}" | sort -n | tr '\n' ' ')"
perl - "$ORIGINAL.bed" "$EXPORTED.bed" "$SORTED_KEPT" <<'PERL' || note_error "BED payload differs from input kept-variant extract"
use strict;
use warnings;
my ($orig_bed, $exp_bed, $kept) = @ARGV;
my @kept = split ' ', $kept;
my $samples = 8;
my $bpv = int(($samples + 3) / 4);

open my $bim, '<', my $bim_path = ($orig_bed =~ s/\.bed$/.bim/r) or die $!;
my @bim_rows;
while (<$bim>) {
  chomp;
  my @f = split /\t/;
  push @bim_rows, { pos => $f[3], idx => scalar @bim_rows };
}

my %idx_by_pos;
for my $row (@bim_rows) {
  $idx_by_pos{$row->{pos}} = $row->{idx} if grep { $_ eq $row->{pos} } @kept;
}

open my $ob, '<', $orig_bed or die $!;
binmode $ob;
read $ob, my $magic, 3 or die "short orig bed";
my $orig_payload = do { local $/; <$ob> };
close $ob;

my $extract = '';
for my $pos (@kept) {
  my $idx = $idx_by_pos{$pos} // die "missing pos $pos";
  my $start = $idx * $bpv;
  $extract .= substr($orig_payload, $start, $bpv);
}

open my $eb, '<', $exp_bed or die $!;
binmode $eb;
read $eb, my $emagic, 3 or die "short exp bed";
my $exp_payload = do { local $/; <$eb> };
close $eb;

die "magic mismatch" if $magic ne $emagic;
die "bed payload mismatch" if $extract ne $exp_payload;
PERL

# Build a kept-only prefix from original files for PLINK --freq (copy, don't --make-bed)
INPUT_KEPT="$WORK/input_kept"
perl - "$ORIGINAL" "$INPUT_KEPT" "$SORTED_KEPT" <<'PERL'
use strict;
use warnings;
my ($prefix, $out, $kept) = @ARGV;
my @kept = split ' ', $kept;
my $samples = 8;
my $bpv = int(($samples + 3) / 4);

open my $bim, '<', "$prefix.bim" or die $!;
my (@rows, %idx_by_pos);
while (<$bim>) {
  chomp;
  my @f = split /\t/;
  my $idx = scalar @rows;
  push @rows, [@f];
  $idx_by_pos{$f[3]} = $idx if grep { $_ eq $f[3] } @kept;
}

open my $obim, '>', "$out.bim" or die $!;
for my $pos (@kept) {
  my $idx = $idx_by_pos{$pos} // die "pos $pos";
  print {$obim} join("\t", @{$rows[$idx]}), "\n";
}
close $obim;

open my $ofam, '>', "$out.fam" or die $!;
open my $ifam, '<', "$prefix.fam" or die $!;
while (<$ifam>) { print {$ofam} $_ }
close $_ for $ifam, $ofam;

open my $obed, '>', "$out.bed" or die $!;
binmode $obed;
open my $ibed, '<', "$prefix.bed" or die $!;
binmode $ibed;
read $ibed, my $magic, 3;
my $payload = do { local $/; <$ibed> };
close $ibed;
print {$obed} $magic;
for my $pos (@kept) {
  my $idx = $idx_by_pos{$pos};
  print {$obed} substr($payload, $idx * $bpv, $bpv);
}
close $obed;
PERL

"$PLINK" --bfile "$INPUT_KEPT" --freq --out "$WORK/input" >/dev/null 2>&1
"$PLINK" --bfile "$EXPORTED" --freq --out "$WORK/exp" >/dev/null 2>&1

while IFS=$'\t' read -r _ _ bp oa1 oa2 omaf och; do
  [[ "$bp" =~ ^[0-9]+$ ]] || continue
  read -r ea1 ea2 emaf ech <<<"$(awk -v bp="$bp" 'NR > 1 && $3 == bp {print $4, $5, $6, $7; exit}' "$WORK/exp.frq")"
  if [[ -z "$ea1" ]]; then
    note_error "exported .frq missing BP $bp"
    continue
  fi
  if [[ "$oa1" != "$ea1" || "$oa2" != "$ea2" ]]; then
    note_error "BP $bp A1/A2 in .frq: input $oa1/$oa2 exported $ea1/$ea2"
  fi
  if [[ "$och" != "$ech" ]]; then
    note_error "BP $bp NCHROBS: input $och exported $ech"
  fi
  awk -v a="$omaf" -v b="$emaf" 'BEGIN { exit ((a+0-b)^2 > 1e-18) }' || \
    note_error "BP $bp MAF: input $omaf exported $emaf"
done < <(awk 'NR > 1 {print $1, $2, $3, $4, $5, $6, $7}' "$WORK/input.frq" | awk '{print $3"\t"$4"\t"$5"\t"$6"\t"$7}')

if [[ "$ERRORS" -gt 0 ]]; then
  echo "PLINK oracle comparison FAILED ($ERRORS issue(s))" >&2
  exit 1
fi

echo "PLINK oracle comparison OK"
for pos in "${KEPT_POSITIONS[@]}"; do
  echo "  pos $pos: input BIM/BED/freq match export"
done

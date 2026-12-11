#!/usr/bin/env bash
#
# Convert PLINK input (PLINK1 --bfile or PLINK2 --pfile) to BGEN and build .bgi index.
#
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  plink_to_bgen.sh (--bfile <prefix> | --pfile <prefix>) --out-prefix <prefix> [options]

Required (choose one):
  --bfile <prefix>           Input PLINK1 prefix (.bed/.bim/.fam)
  --pfile <prefix>           Input PLINK2 prefix (.pgen/.pvar/.psam)

Required:
  --out-prefix <prefix>      Output prefix for .bgen/.sample/.log/.bgi

Options:
  --pfile-vzs                Treat PLINK2 variant file as .pvar.zst (passes "vzs" to --pfile)
  --plink2-bin <path>        plink2 binary path (default: plink2)
  --bgenix-bin <path>        bgenix binary path (default: bgenix)
  --bits <8|16>              BGEN probability precision (default: 8)
  --force                    Overwrite existing .bgen/.sample/.bgi if present
  -h, --help                 Show this help message

Examples (INPUT_DATA=${EMPIROAR_INPUT_DATA_PREFIX:-data/input}):
  ./scripts/plink_to_bgen.sh \
    --bfile "$INPUT_DATA"/plink/array_data_uneven_pop1 \
    --out-prefix data/output/pop1

  ./scripts/plink_to_bgen.sh \
    --pfile "$INPUT_DATA"/plink2/imputed_chr21 \
    --pfile-vzs \
    --out-prefix data/output/chr21_imputed \
    --bits 16
EOF
}

BFILE_PREFIX=""
PFILE_PREFIX=""
PFILE_VZS=0
OUT_PREFIX=""
PLINK2_BIN="plink2"
BGENIX_BIN="bgenix"
BITS="8"
FORCE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --bfile) BFILE_PREFIX="$2"; shift 2 ;;
        --pfile) PFILE_PREFIX="$2"; shift 2 ;;
        --pfile-vzs) PFILE_VZS=1; shift ;;
        --out-prefix) OUT_PREFIX="$2"; shift 2 ;;
        --plink2-bin) PLINK2_BIN="$2"; shift 2 ;;
        --bgenix-bin) BGENIX_BIN="$2"; shift 2 ;;
        --bits) BITS="$2"; shift 2 ;;
        --force) FORCE=1; shift ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown option '$1'" >&2
            usage
            exit 1
            ;;
    esac
done

if [[ -n "$BFILE_PREFIX" && -n "$PFILE_PREFIX" ]]; then
    echo "ERROR: Provide only one input type: --bfile or --pfile." >&2
    exit 1
fi
if [[ -z "$BFILE_PREFIX" && -z "$PFILE_PREFIX" ]]; then
    echo "ERROR: Missing input. Provide --bfile or --pfile." >&2
    exit 1
fi
if [[ -z "$OUT_PREFIX" ]]; then
    echo "ERROR: --out-prefix is required." >&2
    exit 1
fi
if [[ "$BITS" != "8" && "$BITS" != "16" ]]; then
    echo "ERROR: --bits must be 8 or 16." >&2
    exit 1
fi

if ! command -v "$PLINK2_BIN" >/dev/null 2>&1; then
    echo "ERROR: plink2 binary not found/executable: $PLINK2_BIN" >&2
    exit 1
fi
if ! command -v "$BGENIX_BIN" >/dev/null 2>&1; then
    echo "ERROR: bgenix binary not found/executable: $BGENIX_BIN" >&2
    exit 1
fi

if [[ -n "$BFILE_PREFIX" ]]; then
    for input_path in "${BFILE_PREFIX}.bed" "${BFILE_PREFIX}.bim" "${BFILE_PREFIX}.fam"; do
        if [[ ! -f "$input_path" ]]; then
            echo "ERROR: Missing PLINK1 input file: $input_path" >&2
            exit 1
        fi
    done
else
    if [[ "$PFILE_VZS" -eq 1 ]]; then
        expected_pvar="${PFILE_PREFIX}.pvar.zst"
    else
        expected_pvar="${PFILE_PREFIX}.pvar"
    fi
    for input_path in "${PFILE_PREFIX}.pgen" "$expected_pvar" "${PFILE_PREFIX}.psam"; do
        if [[ ! -f "$input_path" ]]; then
            echo "ERROR: Missing PLINK2 input file: $input_path" >&2
            exit 1
        fi
    done
fi

OUT_DIR="$(dirname "$OUT_PREFIX")"
mkdir -p "$OUT_DIR"

BGEN_PATH="${OUT_PREFIX}.bgen"
SAMPLE_PATH="${OUT_PREFIX}.sample"
BGI_PATH="${BGEN_PATH}.bgi"

if [[ "$FORCE" -eq 1 ]]; then
    rm -f "$BGEN_PATH" "$SAMPLE_PATH" "$BGI_PATH"
else
    for output_path in "$BGEN_PATH" "$SAMPLE_PATH" "$BGI_PATH"; do
        if [[ -e "$output_path" ]]; then
            echo "ERROR: Output exists: $output_path (use --force to overwrite)" >&2
            exit 1
        fi
    done
fi

plink_cmd=("$PLINK2_BIN")
if [[ -n "$BFILE_PREFIX" ]]; then
    plink_cmd+=("--bfile" "$BFILE_PREFIX")
else
    if [[ "$PFILE_VZS" -eq 1 ]]; then
        plink_cmd+=("--pfile" "$PFILE_PREFIX" "vzs")
    else
        plink_cmd+=("--pfile" "$PFILE_PREFIX")
    fi
fi
plink_cmd+=(
    "--export" "bgen-1.2" "bits=${BITS}"
    "--out" "$OUT_PREFIX"
)

echo "Running: ${plink_cmd[*]}"
"${plink_cmd[@]}"

if [[ ! -f "$BGEN_PATH" ]]; then
    echo "ERROR: Expected BGEN output not found: $BGEN_PATH" >&2
    exit 1
fi

echo "Running: $BGENIX_BIN -g $BGEN_PATH -index"
"$BGENIX_BIN" -g "$BGEN_PATH" -index

if [[ ! -f "$BGI_PATH" ]]; then
    echo "ERROR: Expected BGEN index not found: $BGI_PATH" >&2
    exit 1
fi

echo "Created:"
echo "  BGEN:   $BGEN_PATH"
echo "  SAMPLE: $SAMPLE_PATH"
echo "  INDEX:  $BGI_PATH"

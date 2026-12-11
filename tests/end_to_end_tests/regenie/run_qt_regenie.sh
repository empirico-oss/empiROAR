#!/bin/bash
#
# Run REGENIE Step 1/2 for QT single-phenotype parity checks (linear / --qt).
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    echo "Usage: $0 --regenie-bin <path> --bed-prefix <prefix> [--bim <path>] [--fam <path>] \\"
    echo "          [--step1-bed-prefix <prefix>] [--step1-bim <path>] [--step1-fam <path>] \\"
    echo "          --phenotype-parquet-dir <dir> --covariate-parquet-dir <dir> \\"
    echo "          --phenotype-id <id> --variant-list <path> --out-dir <dir> \\"
    echo "          [--block-size 250] [--threads 8] [--step1-only]"
}

REGENIE_BIN=""
BED_PREFIX=""
BIM_PATH=""
FAM_PATH=""
STEP1_BED_PREFIX=""
STEP1_BIM_PATH=""
STEP1_FAM_PATH=""
PHENO_PARQUET_DIR=""
COVAR_PARQUET_DIR=""
PHENOTYPE_ID=""
VARIANT_LIST=""
OUT_DIR=""
BLOCK_SIZE="250"
THREADS="8"
STEP1_ONLY=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --regenie-bin) REGENIE_BIN="$2"; shift 2 ;;
        --bed-prefix) BED_PREFIX="$2"; shift 2 ;;
        --bim) BIM_PATH="$2"; shift 2 ;;
        --fam) FAM_PATH="$2"; shift 2 ;;
        --step1-bed-prefix) STEP1_BED_PREFIX="$2"; shift 2 ;;
        --step1-bim) STEP1_BIM_PATH="$2"; shift 2 ;;
        --step1-fam) STEP1_FAM_PATH="$2"; shift 2 ;;
        --phenotype-parquet-dir) PHENO_PARQUET_DIR="$2"; shift 2 ;;
        --covariate-parquet-dir) COVAR_PARQUET_DIR="$2"; shift 2 ;;
        --phenotype-id) PHENOTYPE_ID="$2"; shift 2 ;;
        --variant-list) VARIANT_LIST="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --block-size) BLOCK_SIZE="$2"; shift 2 ;;
        --threads) THREADS="$2"; shift 2 ;;
        --step1-only) STEP1_ONLY=1; shift ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown option '$1'"
            usage
            exit 1
            ;;
    esac
done

if [ -z "$REGENIE_BIN" ] || [ -z "$FAM_PATH" ] || [ -z "$PHENO_PARQUET_DIR" ] || \
   [ -z "$COVAR_PARQUET_DIR" ] || [ -z "$PHENOTYPE_ID" ] || [ -z "$VARIANT_LIST" ] || [ -z "$OUT_DIR" ]; then
    echo "ERROR: Missing required arguments."
    usage
    exit 1
fi

if [ -z "$BED_PREFIX" ] && [ "$STEP1_ONLY" -eq 0 ]; then
    echo "ERROR: --bed-prefix is required unless --step1-only is set."
    usage
    exit 1
fi

if [ ! -x "$REGENIE_BIN" ]; then
    echo "ERROR: REGENIE binary is not executable: $REGENIE_BIN"
    exit 1
fi

if [ -n "$BED_PREFIX" ] && [ -z "$BIM_PATH" ]; then
    BIM_PATH="${BED_PREFIX}.bim"
fi
if [ -z "$STEP1_BED_PREFIX" ]; then
    STEP1_BED_PREFIX="$BED_PREFIX"
fi
if [ -z "$STEP1_BIM_PATH" ]; then
    STEP1_BIM_PATH="${STEP1_BED_PREFIX}.bim"
fi
if [ -z "$STEP1_FAM_PATH" ]; then
    STEP1_FAM_PATH="${STEP1_BED_PREFIX}.fam"
fi

REQUIRED_PATHS=(
    "$STEP1_BED_PREFIX.bed" "$STEP1_BIM_PATH" "$STEP1_FAM_PATH"
    "$FAM_PATH" "$PHENO_PARQUET_DIR" "$COVAR_PARQUET_DIR" "$VARIANT_LIST"
)
if [ "$STEP1_ONLY" -eq 0 ]; then
    REQUIRED_PATHS+=("$BED_PREFIX.bed" "$BIM_PATH")
fi
for required_path in "${REQUIRED_PATHS[@]}"; do
    if [ ! -e "$required_path" ]; then
        echo "ERROR: Required input path not found: $required_path"
        exit 1
    fi
done

INPUT_DIR="$OUT_DIR/input"
STEP1_DIR="$OUT_DIR/step1"
STEP2_DIR="$OUT_DIR/step2"
LOG_DIR="$OUT_DIR/logs"
mkdir -p "$INPUT_DIR" "$STEP1_DIR" "$STEP2_DIR" "$LOG_DIR"

PLINK_PREFIX="$INPUT_DIR/plink_input"
if [ "$STEP1_ONLY" -eq 0 ]; then
    cp "$BED_PREFIX.bed" "${PLINK_PREFIX}.bed"
    cp "$BIM_PATH" "${PLINK_PREFIX}.bim"
    awk '{print $2, $2, $3, $4, $5, $6}' "${BED_PREFIX}.fam" > "${PLINK_PREFIX}.fam"
fi

STEP1_PLINK_PREFIX="$INPUT_DIR/plink_step1_input"
cp "$STEP1_BED_PREFIX.bed" "${STEP1_PLINK_PREFIX}.bed"
cp "$STEP1_BIM_PATH" "${STEP1_PLINK_PREFIX}.bim"
cp "$STEP1_FAM_PATH" "${STEP1_PLINK_PREFIX}.fam"

uv run --script "$SCRIPT_DIR/prepare_bt_regenie_inputs.py" \
    --trait qt \
    --fam "$FAM_PATH" \
    --phenotype-parquet-dir "$PHENO_PARQUET_DIR" \
    --covariate-parquet-dir "$COVAR_PARQUET_DIR" \
    --phenotype-id "$PHENOTYPE_ID" \
    --out-dir "$INPUT_DIR" \
    > "$LOG_DIR/prepare_inputs.log" 2>&1

STEP1_PREFIX="$STEP1_DIR/out_regenie_step1"
STEP2_PREFIX="$STEP2_DIR/out_regenie_step2"

"$REGENIE_BIN" \
    --step 1 \
    --bed "$STEP1_PLINK_PREFIX" \
    --phenoFile "$INPUT_DIR/phenotype.txt" \
    --covarFile "$INPUT_DIR/covariates.txt" \
    --phenoCol "$PHENOTYPE_ID" \
    --keep "$INPUT_DIR/keep_samples.txt" \
    --qt \
    --bsize "$BLOCK_SIZE" \
    --threads "$THREADS" \
    --out "$STEP1_PREFIX" \
    > "$LOG_DIR/regenie_step1.log" 2>&1

STEP1_LOCO_FILE="${STEP1_PREFIX}_1.loco"

if [ ! -f "$STEP1_LOCO_FILE" ]; then
    echo "ERROR: Expected REGENIE Step 1 LOCO file not found: $STEP1_LOCO_FILE"
    exit 1
fi

echo "REGENIE Step 1 LOCO: $STEP1_LOCO_FILE"

if [ "$STEP1_ONLY" -eq 1 ]; then
    echo "Step-1-only mode: skipping REGENIE Step 2."
    exit 0
fi

"$REGENIE_BIN" \
    --step 2 \
    --bed "$PLINK_PREFIX" \
    --phenoFile "$INPUT_DIR/phenotype.txt" \
    --covarFile "$INPUT_DIR/covariates.txt" \
    --phenoCol "$PHENOTYPE_ID" \
    --keep "$INPUT_DIR/keep_samples.txt" \
    --extract "$VARIANT_LIST" \
    --pred "${STEP1_PREFIX}_pred.list" \
    --qt \
    --minMAC 0.5 \
    --bsize "$BLOCK_SIZE" \
    --threads "$THREADS" \
    --out "$STEP2_PREFIX" \
    > "$LOG_DIR/regenie_step2.log" 2>&1

STEP2_FILE="${STEP2_PREFIX}_${PHENOTYPE_ID}.regenie"

if [ ! -f "$STEP2_FILE" ]; then
    echo "ERROR: Expected REGENIE Step 2 output file not found: $STEP2_FILE"
    exit 1
fi

echo "REGENIE Step 2 GWAS: $STEP2_FILE"

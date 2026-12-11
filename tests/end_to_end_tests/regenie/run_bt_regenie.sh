#!/bin/bash
#
# Run REGENIE Step 1/2 for BT single-phenotype parity checks.
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    echo "Usage: $0 --regenie-bin <path> --bed-prefix <prefix> [--bim <path>] [--fam <path>] \\"
    echo "          [--step1-bed-prefix <prefix>] [--step1-bim <path>] [--step1-fam <path>] \\"
    echo "          --phenotype-parquet-dir <dir> --covariate-parquet-dir <dir> \\"
    echo "          --phenotype-id <id> --variant-list <path> --out-dir <dir> \\"
    echo "          [--block-size 250] [--p-threshold 0.05] [--min-mac 0.5] [--threads 8]"
    echo "          [--no-approx-step2] [--score-only] [--spa] [--step1-only]"
    echo "          [--external-pred-list <path>]"
    echo ""
    echo "Step 2 correction modes (mutually exclusive):"
    echo "  (default)          --firth --approx --pThresh"
    echo "  --no-approx-step2  --firth (exact, no approximation)"
    echo "  --score-only       uncorrected score test (no Firth, no SPA)"
    echo "  --spa              saddlepoint approximation (--spa --pThresh)"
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
P_THRESHOLD="0.05"
P_THRESHOLD_SET=0
MIN_MAC="0.5"
THREADS="8"
STEP2_USE_APPROX=1
STEP2_SCORE_ONLY=0
STEP2_USE_SPA=0
STEP1_ONLY=0
EXTERNAL_PRED_LIST=""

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
        --p-threshold) P_THRESHOLD="$2"; P_THRESHOLD_SET=1; shift 2 ;;
        --min-mac) MIN_MAC="$2"; shift 2 ;;
        --threads) THREADS="$2"; shift 2 ;;
        --no-approx-step2) STEP2_USE_APPROX=0; shift ;;
        --score-only) STEP2_SCORE_ONLY=1; shift ;;
        --spa) STEP2_USE_SPA=1; shift ;;
        --step1-only) STEP1_ONLY=1; shift ;;
        --external-pred-list) EXTERNAL_PRED_LIST="$2"; shift 2 ;;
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

if [ "$STEP2_SCORE_ONLY" -eq 1 ]; then
    if [ "$STEP2_USE_APPROX" -eq 0 ]; then
        echo "ERROR: --score-only is mutually exclusive with --no-approx-step2 (Firth is disabled)."
        exit 1
    fi
    if [ "$P_THRESHOLD_SET" -eq 1 ]; then
        echo "ERROR: --score-only is mutually exclusive with --p-threshold (Firth fallback is disabled)."
        exit 1
    fi
    if [ "$STEP2_USE_SPA" -eq 1 ]; then
        echo "ERROR: --score-only and --spa are mutually exclusive."
        exit 1
    fi
fi

if [ "$STEP2_USE_SPA" -eq 1 ] && [ "$STEP2_USE_APPROX" -eq 0 ]; then
    echo "ERROR: --spa and --no-approx-step2 are mutually exclusive."
    exit 1
fi

if [ -n "$EXTERNAL_PRED_LIST" ]; then
    # External pred list short-circuits Step 1 entirely. The motivating use
    # case is the cancellation-regime fixture: a synthetic LOCO offset is
    # injected into BOTH Empiroar (--loco-root) and REGENIE (--pred) so that
    # any divergence in the score test is isolated from LOCO-source
    # differences. --step1-only wants the opposite (Step 1 outputs only) and
    # is therefore incompatible.
    if [ "$STEP1_ONLY" -eq 1 ]; then
        echo "ERROR: --external-pred-list and --step1-only are mutually exclusive."
        exit 1
    fi
    if [ ! -f "$EXTERNAL_PRED_LIST" ]; then
        echo "ERROR: --external-pred-list path does not exist: $EXTERNAL_PRED_LIST"
        exit 1
    fi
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
    "$FAM_PATH" "$PHENO_PARQUET_DIR" "$COVAR_PARQUET_DIR" "$VARIANT_LIST"
)
if [ -z "$EXTERNAL_PRED_LIST" ]; then
    REQUIRED_PATHS+=("$STEP1_BED_PREFIX.bed" "$STEP1_BIM_PATH" "$STEP1_FAM_PATH")
fi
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
    # The .fam paired with the Step-2 .bed MUST be the .fam co-located with
    # that .bed: REGENIE reads `ceil(N_fam/4)` bytes per variant from the
    # .bed, so a mis-sized .fam (e.g. the cohort .fam against an all-samples
    # .bed) misaligns every byte after the first. The cohort restriction is
    # applied separately via `--keep $INPUT_DIR/keep_samples.txt` (built by
    # prepare_bt_regenie_inputs.py from $FAM_PATH).
    awk '{print $2, $2, $3, $4, $5, $6}' "${BED_PREFIX}.fam" > "${PLINK_PREFIX}.fam"
fi

STEP1_PLINK_PREFIX="$INPUT_DIR/plink_step1_input"
if [ -z "$EXTERNAL_PRED_LIST" ]; then
    cp "$STEP1_BED_PREFIX.bed" "${STEP1_PLINK_PREFIX}.bed"
    cp "$STEP1_BIM_PATH" "${STEP1_PLINK_PREFIX}.bim"
    cp "$STEP1_FAM_PATH" "${STEP1_PLINK_PREFIX}.fam"
fi

uv run --script "$SCRIPT_DIR/prepare_bt_regenie_inputs.py" \
    --trait bt \
    --fam "$FAM_PATH" \
    --phenotype-parquet-dir "$PHENO_PARQUET_DIR" \
    --covariate-parquet-dir "$COVAR_PARQUET_DIR" \
    --phenotype-id "$PHENOTYPE_ID" \
    --out-dir "$INPUT_DIR" \
    > "$LOG_DIR/prepare_inputs.log" 2>&1

STEP1_PREFIX="$STEP1_DIR/out_regenie_step1"
STEP2_PREFIX="$STEP2_DIR/out_regenie_step2"

if [ -z "$EXTERNAL_PRED_LIST" ]; then
    "$REGENIE_BIN" \
        --step 1 \
        --bed "$STEP1_PLINK_PREFIX" \
        --phenoFile "$INPUT_DIR/phenotype.txt" \
        --covarFile "$INPUT_DIR/covariates.txt" \
        --phenoCol "$PHENOTYPE_ID" \
        --keep "$INPUT_DIR/keep_samples.txt" \
        --bt \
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
    PRED_LIST_PATH="${STEP1_PREFIX}_pred.list"
else
    echo "External pred list provided; skipping REGENIE Step 1."
    echo "  pred list: $EXTERNAL_PRED_LIST"
    PRED_LIST_PATH="$EXTERNAL_PRED_LIST"
fi

if [ "$STEP1_ONLY" -eq 1 ]; then
    echo "Step-1-only mode: skipping REGENIE Step 2."
    exit 0
fi

if [ "$STEP2_USE_SPA" -eq 1 ]; then
    "$REGENIE_BIN" \
        --step 2 \
        --bed "$PLINK_PREFIX" \
        --phenoFile "$INPUT_DIR/phenotype.txt" \
        --covarFile "$INPUT_DIR/covariates.txt" \
        --phenoCol "$PHENOTYPE_ID" \
        --keep "$INPUT_DIR/keep_samples.txt" \
        --extract "$VARIANT_LIST" \
        --pred "$PRED_LIST_PATH" \
        --bt \
        --spa \
        --pThresh "$P_THRESHOLD" \
        --minMAC "$MIN_MAC" \
        --bsize "$BLOCK_SIZE" \
        --threads "$THREADS" \
        --out "$STEP2_PREFIX" \
        > "$LOG_DIR/regenie_step2.log" 2>&1
elif [ "$STEP2_SCORE_ONLY" -eq 1 ]; then
    "$REGENIE_BIN" \
        --step 2 \
        --bed "$PLINK_PREFIX" \
        --phenoFile "$INPUT_DIR/phenotype.txt" \
        --covarFile "$INPUT_DIR/covariates.txt" \
        --phenoCol "$PHENOTYPE_ID" \
        --keep "$INPUT_DIR/keep_samples.txt" \
        --extract "$VARIANT_LIST" \
        --pred "$PRED_LIST_PATH" \
        --bt \
        --minMAC "$MIN_MAC" \
        --bsize "$BLOCK_SIZE" \
        --threads "$THREADS" \
        --out "$STEP2_PREFIX" \
        > "$LOG_DIR/regenie_step2.log" 2>&1
elif [ "$STEP2_USE_APPROX" -eq 1 ]; then
    "$REGENIE_BIN" \
        --step 2 \
        --bed "$PLINK_PREFIX" \
        --phenoFile "$INPUT_DIR/phenotype.txt" \
        --covarFile "$INPUT_DIR/covariates.txt" \
        --phenoCol "$PHENOTYPE_ID" \
        --keep "$INPUT_DIR/keep_samples.txt" \
        --extract "$VARIANT_LIST" \
        --pred "$PRED_LIST_PATH" \
        --bt \
        --firth \
        --approx \
        --pThresh "$P_THRESHOLD" \
        --minMAC "$MIN_MAC" \
        --bsize "$BLOCK_SIZE" \
        --threads "$THREADS" \
        --out "$STEP2_PREFIX" \
        > "$LOG_DIR/regenie_step2.log" 2>&1
else
    "$REGENIE_BIN" \
        --step 2 \
        --bed "$PLINK_PREFIX" \
        --phenoFile "$INPUT_DIR/phenotype.txt" \
        --covarFile "$INPUT_DIR/covariates.txt" \
        --phenoCol "$PHENOTYPE_ID" \
        --keep "$INPUT_DIR/keep_samples.txt" \
        --extract "$VARIANT_LIST" \
        --pred "$PRED_LIST_PATH" \
        --bt \
        --firth \
        --pThresh "$P_THRESHOLD" \
        --minMAC "$MIN_MAC" \
        --bsize "$BLOCK_SIZE" \
        --threads "$THREADS" \
        --out "$STEP2_PREFIX" \
        > "$LOG_DIR/regenie_step2.log" 2>&1
fi

STEP2_FILE="${STEP2_PREFIX}_${PHENOTYPE_ID}.regenie"

if [ ! -f "$STEP2_FILE" ]; then
    echo "ERROR: Expected REGENIE Step 2 output file not found: $STEP2_FILE"
    exit 1
fi

echo "REGENIE Step 2 GWAS: $STEP2_FILE"

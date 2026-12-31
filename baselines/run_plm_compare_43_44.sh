#!/usr/bin/env bash
set -Eeuo pipefail

# Train seeds 43/44 for ESM-2, ESM-C, and DPLM, then test seeds 42/43/44.
# Place this script beside train_val_plm_compare.py, test_plm_compare.py,
# input.py, evaluation.py, and train_val_v4.py.

PYTHON="${PYTHON:-python3}"
GPU_ID="${GPU_ID:-3}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs_plm_compare}"
DATA_ROOT="${DATA_ROOT:-../final_dataset}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

TRAIN_SCRIPT="train_val_plm_compare.py"
TEST_SCRIPT="test_plm_compare.py"
LOG_DIR="$OUTPUT_ROOT/logs"
mkdir -p "$LOG_DIR"

for FILE in "$TRAIN_SCRIPT" "$TEST_SCRIPT" input.py evaluation.py train_val_v4.py; do
    if [[ ! -f "$FILE" ]]; then
        echo "[ERROR] Required file not found: $SCRIPT_DIR/$FILE" >&2
        exit 1
    fi
done

echo "============================================================"
echo "[INFO] PLM comparison: train seeds 43,44; test seeds 42,43,44"
echo "[INFO] Python    : $PYTHON"
echo "[INFO] GPU       : $GPU_ID (visible inside Python as cuda:0)"
echo "[INFO] Data root : $DATA_ROOT"
echo "[INFO] Output    : $OUTPUT_ROOT"
echo "============================================================"

"$PYTHON" --version

run_train() {
    local model="$1"
    local backbone="$2"
    shift 2
    local logfile="$LOG_DIR/${model}_train_seed43_44.log"

    echo
    echo "[INFO] Training $model (seeds 43,44)"
    "$PYTHON" -u "$TRAIN_SCRIPT" \
        --model "$model" \
        --backbone "$backbone" \
        --datasets all \
        --seeds 43,44 \
        --data-root "$DATA_ROOT" \
        --output-dir "$OUTPUT_ROOT" \
        "$@" 2>&1 | tee "$logfile"
}

run_train "esm2_150m" "facebook/esm2_t30_150M_UR50D"
run_train "esmc_300m" "biohub/ESMC-300M"
run_train "dplm_150m" "Synthyra/DPLM-150M" --trust-remote-code

echo
echo "[INFO] Training complete. Starting test for seeds 42,43,44."

for MODEL in esm2_150m esmc_300m dplm_150m; do
    LOG_FILE="$LOG_DIR/${MODEL}_test_seed42_43_44.log"
    echo
    echo "[INFO] Testing $MODEL (seeds 42,43,44)"
    "$PYTHON" -u "$TEST_SCRIPT" \
        --model "$MODEL" \
        --datasets all \
        --seeds 42,43,44 \
        --data-root "$DATA_ROOT" \
        --output-dir "$OUTPUT_ROOT" 2>&1 | tee "$LOG_FILE"
done

echo
echo "============================================================"
echo "[DONE] Training summaries: $OUTPUT_ROOT/*_training_summary.csv"
echo "[DONE] Test summaries    : $OUTPUT_ROOT/test_summaries/"
echo "[DONE] Logs              : $LOG_DIR/"
echo "============================================================"

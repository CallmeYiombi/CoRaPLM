#!/usr/bin/env bash
set -Eeuo pipefail

# PLM comparison runner: train/validate and then test all registered datasets.
# Keep this script beside train_val_plm_compare.py, test_plm_compare.py,
# input.py, evaluation.py, and train_val_v4.py.

PYTHON="${PYTHON:-python3}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TRAIN_SCRIPT="train_val_plm_compare.py"
TEST_SCRIPT="test_plm_compare.py"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs_plm_compare}"
LOG_DIR="${OUTPUT_ROOT}/logs"
SEED="${SEED:-42}"
GPU_ID="${GPU_ID:-3}"
DATA_ROOT="${DATA_ROOT:-../final_dataset}"

# Optional ProtMamba Hugging Face-compatible single-sequence wrapper.
PROTMAMBA_BACKBONE="${PROTMAMBA_BACKBONE:-}"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
mkdir -p "$LOG_DIR"

echo "============================================================"
echo "[INFO] PLM comparison run"
echo "[INFO] Directory : $SCRIPT_DIR"
echo "[INFO] Python    : $PYTHON"
echo "[INFO] GPU       : $GPU_ID (visible as cuda:0 inside Python)"
echo "[INFO] Seed      : $SEED"
echo "[INFO] Data root : $DATA_ROOT"
echo "[INFO] Output    : $OUTPUT_ROOT"
echo "============================================================"

for FILE in "$TRAIN_SCRIPT" "$TEST_SCRIPT" input.py evaluation.py train_val_v4.py; do
    if [[ ! -f "$FILE" ]]; then
        echo "[ERROR] Required file not found: $SCRIPT_DIR/$FILE" >&2
        exit 1
    fi
done

"$PYTHON" --version
echo "[INFO] Checking CLI arguments..."
"$PYTHON" "$TRAIN_SCRIPT" --help >/dev/null
"$PYTHON" "$TEST_SCRIPT" --help >/dev/null
echo "[INFO] CLI checks passed."

run_model() {
    local model_name="$1" backbone="$2" trust_remote="$3"
    local log_file="$LOG_DIR/${model_name}_seed${SEED}.log"
    local train_status=0 test_status=0
    local -a train_cmd=("$PYTHON" -u "$TRAIN_SCRIPT"
        --model "$model_name" --backbone "$backbone"
        --output-dir "$OUTPUT_ROOT" --data-root "$DATA_ROOT"
        --datasets all --seeds "$SEED")
    local -a test_cmd=("$PYTHON" -u "$TEST_SCRIPT"
        --model "$model_name" --output-dir "$OUTPUT_ROOT"
        --data-root "$DATA_ROOT" --datasets all --seeds "$SEED")

    if [[ "$trust_remote" == "yes" ]]; then
        train_cmd+=(--trust-remote-code)
    fi

    echo
    echo "============================================================"
    echo "[INFO] Model    : $model_name"
    echo "[INFO] Backbone : $backbone"
    echo "[INFO] Log      : $log_file"
    echo "============================================================"

    echo "[INFO] Training + validation..."
    if "${train_cmd[@]}" 2>&1 | tee "$log_file"; then
        echo "[INFO] Training command completed."
    else
        train_status=$?
        echo "[ERROR] Training process exited with code $train_status; see $log_file" | tee -a "$log_file"
    fi

    # Test script records each missing checkpoint/error as a row in its summary,
    # so invoke it even when only some dataset runs produced checkpoints.
    echo "[INFO] Test evaluation (all datasets; missing checkpoints are reported)..."
    if "${test_cmd[@]}" 2>&1 | tee -a "$log_file"; then
        echo "[INFO] Test command completed."
    else
        test_status=$?
        echo "[ERROR] Test process exited with code $test_status; see $log_file" | tee -a "$log_file"
    fi

    echo "[INFO] Model summary: $OUTPUT_ROOT/${model_name}_training_summary.csv"
    echo "[INFO] Test summary : $OUTPUT_ROOT/test_summaries/${model_name}_test_summary.csv"
    if (( train_status != 0 || test_status != 0 )); then
        echo "[WARNING] $model_name completed with a process-level error (train=$train_status, test=$test_status)."
    fi
}

run_model "esm2_150m" "facebook/esm2_t30_150M_UR50D" no
run_model "esmc_300m" "biohub/ESMC-300M" no
run_model "dplm_150m" "Synthyra/DPLM-150M" yes

if [[ -n "$PROTMAMBA_BACKBONE" ]]; then
    run_model "protmamba" "$PROTMAMBA_BACKBONE" no
else
    echo
    echo "[SKIP] ProtMamba not run: set PROTMAMBA_BACKBONE to a compatible wrapper."
    echo "[INFO] The provided Python model loader expects an AutoModel-compatible wrapper;"
    echo "       it does not implement ProtMamba's official custom loading protocol."
fi

echo
echo "============================================================"
echo "[DONE] Configured experiments finished."
echo "[INFO] Training summaries: $OUTPUT_ROOT/*_training_summary.csv"
echo "[INFO] Test summaries    : $OUTPUT_ROOT/test_summaries/"
echo "[INFO] Logs              : $LOG_DIR/"
echo "============================================================"

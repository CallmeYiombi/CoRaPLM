#!/bin/bash
# Five-seed ablation runs (2026-12-29, review round 2, major 2).
#
# Only PDB-Jespersen and SAbDab-Liberis are run: they are the two tasks in
# Table 3, and the cheapest two in the study. The 17-task performance table
# stays at three seeds, because its comparisons are paired against baseline
# runs held as CSVs in externaldata/ that we cannot extend from here.
#
#   bash worker_seed5.sh <GPU>        one per GPU; they share jobs_seed5.txt
#   SEEDS="45 46" bash worker_seed5.sh <GPU>   restrict to some seeds
#   python3 status_seed5.py           progress
#
# Three arms, all from the current code:
#   b62/           full model          (BLOSUM62 active, stability loss on)
#   b62_nostab/    --stability-weight 0
#   b62_noblosum/  --blosum-weight 0
# b62/ and b62_nostab/ already hold seeds 42-44, so only 45 and 46 are added.
# b62_noblosum/ is run for all five seeds: Table 3's "No BLOSUM" column has so
# far come from the reported runs in d_base/ and dl_b16sw2/, which are
# mathematically the w_BLOSUM = 0 arm but were produced by the pre-2026-12-14
# code and do not record blosum_source at all. Re-running the arm here keeps
# all three columns on one code version.
#
# A job starts only if the GPU has room for it. Failed jobs are not retried:
# read logs/<job>.txt, delete claims_seed5/<job>/, then relaunch — finished
# steps are skipped.
set -u
cd "$(dirname "$0")" || exit 1
GPU=${1:?usage: bash worker_seed5.sh <GPU>}
SEEDS=${SEEDS:-42 43 44 45 46}
JOBS=${JOBS:-jobs_seed5.txt}
ROOT=${ROOT:-$(cd "$(dirname "$0")" && pwd)}
PY=${PY:-$ROOT/.venv/bin/python}
DATA=$ROOT/final_dataset
BB=Synthyra/DPLM-150M
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$ROOT/pylib_biopython   # biopython is deliberately not in .venv
export HF_HOME=${HF_HOME:-$HOME/hf_cache} HF_HUB_CACHE=${HF_HUB_CACHE:-$HOME/hf_cache/hub}
export HF_HUB_OFFLINE=1                   # pin the backbone to revision 7b27673
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CFR_MASK_CURVE=1 CFR_MASK_RATIOS=0.05,0.10,0.20,0.30 CFR_MASK_REPEATS=2
EVAL="--batch-size 8 --random-repeats 2 --n-bootstrap 100"
mkdir -p claims_seed5 logs

free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU"; }
now() { date '+%m-%d %H:%M'; }

# Measured peak_reserved_gb over seeds 42-44 was 37.9 GB for PDB and 7.0 GB for
# liberis; these thresholds keep the padding used by worker_rerun_b62.sh.
need_mb() { case $1 in PDB) echo 92000 ;; *) echo 18000 ;; esac; }

# What run_config.json must say for each arm, so a mislabelled run cannot be
# written into the table. Note that its "blosum_source" field is the
# --blosum-source *argument*, not model.blosum_source: with --blosum-weight 0
# the model sets its own source to identity but the config still reads
# "blosum62". The weight is therefore what separates the arms, and the source
# is only checked where BLOSUM62 is meant to be active (the pre-2026-12-14 code
# wrote no source field at all, which is what that check catches).
want_weight() { case $1 in b62_noblosum) echo 0 ;; *) echo 0.5 ;; esac; }

run_job() {   # outdir task seed train-flags
  local od=$1 ds=$2 sd=$3 flags=$4
  local run="$od/$ds/cf_rationale/seed_$sd"
  local same="${od}_plmeval/$ds/cf_rationale/seed_$sd" mask="${od}_mask/${ds}_s$sd"

  echo "### 1/4 train  $(now)"
  if [ ! -f "$run/train_resource_usage.json" ]; then
    $PY train_val.py --datasets "$ds" --seeds "$sd" --data-root "$DATA" \
      --output-dir "$od" --backbone "$BB" $flags || return 1
  fi
  # Read it back from the run's own config, so a resumed job is checked too.
  $PY -c "
import json,sys
h=json.load(open('$run/run_config.json')); h=h.get('hparams',h)
w=float(h.get('blosum_weight', -1))
ok = w == float('$(want_weight "$od")')
if ok and w != 0:
    ok = h.get('blosum_source') == 'blosum62'
sys.exit(0 if ok else 1)" \
    || { echo "substitution distribution does not match the arm: $run/run_config.json (expected blosum_weight=$(want_weight "$od"))"; return 1; }

  # Both tasks are residue-level and carry the faithfulness argument, so all
  # three evaluation passes run. Table 3 itself reads only the first one.
  echo "### 2/4 evaluate: own substitution  $(now)"
  if [ ! -f "$run/test/test_config.json" ]; then
    $PY test_ext.py --datasets "$ds" --seeds "$sd" --data-root "$DATA" --output-dir "$od" $EVAL || return 1
  fi
  echo "### 3/4 evaluate: PLM-only substitution (same perturbation across arms)  $(now)"
  if [ ! -f "$same/test/test_config.json" ]; then
    mkdir -p "$same" && ln -sfn "$PWD/$run/best_model.pt" "$same/best_model.pt" || return 1
    $PY test_ext.py --datasets "$ds" --seeds "$sd" --data-root "$DATA" \
      --output-dir "${od}_plmeval" $EVAL --eval-blosum-weight 0 || return 1
  fi
  echo "### 4/4 evaluate: mask token 10%  $(now)"
  if [ ! -f "$mask/three_seed_summary.csv" ]; then
    [ -e "$mask" ] && mv "$mask" "$mask.incomplete.$(date +%s)"
    mkdir -p "${od}_mask"
    $PY evaluate_masking.py --datasets "$ds" --seeds "$sd" --data-root "$DATA" \
      --checkpoint-root "$od" --results-dir "$mask" --random-repeats 10 || return 1
  fi
}

echo "[gpu$GPU] START $(now)  seeds: $SEEDS"
while :; do
  waiting=0
  while IFS=$'\t' read -r od ds sd flags <&3; do
    key="${od}__${ds}__s${sd}"
    [[ " $SEEDS " == *" $sd "* ]] || continue
    [ -d "claims_seed5/$key" ] && continue
    if [ "$(free_mb)" -lt "$(need_mb "$ds")" ]; then waiting=1; continue; fi
    mkdir "claims_seed5/$key" 2>/dev/null || continue
    echo "[gpu$GPU] start $key  $(now)"
    run_job "$od" "$ds" "$sd" "$flags" > "logs/${key}.txt" 2>&1
    rc=$?
    echo $rc > "claims_seed5/$key/exit"
    echo "[gpu$GPU] done  $key  exit=$rc  $(now)"
  done 3< "$JOBS"
  [ $waiting -eq 0 ] && break
  echo "[gpu$GPU] waiting: $(free_mb) MB free is not enough to start the remaining job  $(now)"
  sleep 300
done
echo "[gpu$GPU] ALL-DONE $(now)"

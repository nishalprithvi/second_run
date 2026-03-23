#!/bin/bash
#SBATCH --partition=MGPU-TC2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --time=06:00:00
#SBATCH --mem=30G
#SBATCH --job-name=ai6103_train
#SBATCH --output=./job_logs/train_%j.out
#SBATCH --error=./job_logs/train_%j.err

set -euo pipefail
BASE_DIR=${BASE_DIR:-/home/msai/prithvi005/deepLearning/assignment}
cd "$BASE_DIR"
source "$BASE_DIR/env/venv/bin/activate"
export PYTHONPATH="$BASE_DIR:${PYTHONPATH:-}"

: "${EXP_NAME:?required}"
: "${LR:?required}"
: "${EPOCHS_TOTAL:?required}"
SCHEDULER=${SCHEDULER:-none}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.0}
MIXUP_ALPHA=${MIXUP_ALPHA:-0.0}
NUM_WORKERS=${NUM_WORKERS:-8}
SEED=${SEED:-6103}

set +e
python -m src.train \
  --experiment-name "$EXP_NAME" \
  --data-root "$BASE_DIR/data/raw" \
  --summaries-dir "$BASE_DIR/summaries" \
  --checkpoints-dir "$BASE_DIR/checkpoints" \
  --logs-dir "$BASE_DIR/logs" \
  --state-file "$BASE_DIR/state/assignment_state.json" \
  --preprocess-stats "$BASE_DIR/summaries/preprocessing_stats.json" \
  --lr "$LR" \
  --epochs-total "$EPOCHS_TOTAL" \
  --batch-size 128 \
  --weight-decay "$WEIGHT_DECAY" \
  --scheduler "$SCHEDULER" \
  --mixup-alpha "$MIXUP_ALPHA" \
  --num-workers "$NUM_WORKERS" \
  --seed "$SEED" \
  --resume \
  --time-limit-seconds 21600 \
  --guard-seconds 900
rc=$?
set -e

if [ $rc -eq 3 ]; then
  echo "[$(date -Is)] Time-guard exit for $EXP_NAME, auto-submitting resume job"
  sbatch --job-name="$EXP_NAME" --export=ALL,BASE_DIR="$BASE_DIR",EXP_NAME="$EXP_NAME",LR="$LR",EPOCHS_TOTAL="$EPOCHS_TOTAL",SCHEDULER="$SCHEDULER",WEIGHT_DECAY="$WEIGHT_DECAY",MIXUP_ALPHA="$MIXUP_ALPHA",NUM_WORKERS="$NUM_WORKERS",SEED="$SEED" slurm/train.slurm
  exit 0
fi

exit $rc

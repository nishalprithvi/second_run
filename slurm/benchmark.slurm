#!/bin/bash
#SBATCH --partition=MGPU-TC2
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --time=06:00:00
#SBATCH --mem=30G
#SBATCH --job-name=ai6103_bench
#SBATCH --output=./job_logs/benchmark_%j.out
#SBATCH --error=./job_logs/benchmark_%j.err

set -euo pipefail
BASE_DIR=${BASE_DIR:-/home/msai/prithvi005/deepLearning/assignment}
cd "$BASE_DIR"
source "$BASE_DIR/env/venv/bin/activate"
export PYTHONPATH="$BASE_DIR:${PYTHONPATH:-}"
python -m src.benchmark \
  --data-root "$BASE_DIR/data/raw" \
  --summaries-dir "$BASE_DIR/summaries" \
  --logs-dir "$BASE_DIR/logs" \
  --batch-size 128 \
  --num-workers 8 \
  --lr 0.1 \
  --time-limit-seconds 21600 \
  --guard-seconds 900

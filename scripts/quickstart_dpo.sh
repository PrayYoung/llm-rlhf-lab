#!/usr/bin/env bash
set -euo pipefail

# Author: peiyan yang
# Minimal end-to-end pipeline for data preparation, DPO training, and evaluation.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "${REPO_ROOT}"

python data/download_and_prepare.py --datasets hh-rlhf --out_dir data/processed

python dpo/run_dpo.py \
  --config configs/train_dpo.yaml \
  --model configs/model.yaml \
  --data data/processed/hhrlhf_dpo.jsonl \
  --output_dir runs/dpo_minimal

python eval/simple_tasks_eval.py --model_dir runs/dpo_minimal --out runs/dpo_minimal/simple_eval.md

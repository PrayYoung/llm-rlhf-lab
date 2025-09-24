#!/usr/bin/env bash
set -euo pipefail

# Author: peiyan yang
# Full PPO pipeline (SFT -> RM -> PPO) on processed datasets.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

python data/download_and_prepare.py --datasets hh-rlhf --out_dir data/processed

python sft/run_sft.py --config configs/train_sft.yaml --model configs/model.yaml --output_dir runs/sft_ckpt

python rm/run_rm_train.py --config configs/train_rm.yaml --data data/processed/hhrlhf_pairwise.jsonl --output_dir runs/rm_ckpt

python ppo/run_ppo.py \
  --config configs/train_ppo.yaml \
  --model configs/model.yaml \
  --policy_ckpt runs/sft_ckpt \
  --reward_ckpt runs/rm_ckpt \
  --output_dir runs/ppo_ckpt

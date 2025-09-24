# llm-rlhf-lab

llm-rlhf-lab is a lightweight yet production-minded repository for learning and practicing LLM alignment with Direct Preference Optimization (DPO) and the classic RLHF pipeline (SFT → Reward Model → PPO). It focuses on clarity, reproducibility, and minimal-GPU experimentation while leaning on the Hugging Face ecosystem.

## 🎯 Highlights

- **Two Alignment Paths**: Run a minimal single-GPU DPO example or follow the full PPO workflow end to end.
- **Unified Preference Format**: All converters emit `{ "prompt", "chosen", "rejected" }` records and a shared chat template for multi-turn dialogues.
- **GPU-Friendly Defaults**: QLoRA, gradient accumulation, mixed precision, optional FlashAttention and ZeRO-3.
- **Engineering Value**: Typer CLIs, YAML configs, logging + reproducibility artifacts, RewardBench + lightweight evals, and pytest smoke tests.
- **Hugging Face Native**: Uses transformers, trl, datasets, peft, accelerate, bitsandbytes, and evaluate. Zero proprietary APIs.

---

## Table of Contents

1. [Environment Setup](#environment-setup)
2. [Data Download & Conversion](#data-download--conversion)
3. [Configuration Files](#configuration-files)
4. [Minimal DPO Run](#minimal-dpo-run)
5. [Full PPO Walkthrough](#full-ppo-walkthrough)
6. [Evaluation & Reporting](#evaluation--reporting)
7. [Logging & Reproducibility](#logging--reproducibility)
8. [FAQ](#faq)
9. [Experiment Log Template](#experiment-log-template)
10. [References](#references)

---

## Environment Setup

Python 3.10+ is recommended. Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

Verify that critical libraries, GPU support, and optional accelerators are available:

```bash
python scripts/verify_env.py
```

> ⚠️ PyTorch wheels are GPU-agnostic in this repo. Install a CUDA-specific build if your setup requires it.

---

## Data Download & Conversion

Download `Anthropic/hh-rlhf` and `stanfordnlp/SHP` and convert them into the unified preference schema. Derived splits for SFT, RM, and PPO prompts are created automatically.

```bash
python data/download_and_prepare.py --datasets hh-rlhf shp --out_dir data/processed
```

Key outputs:

| File | Description |
| --- | --- |
| `data/processed/hhrlhf_dpo.jsonl` | HH-RLHF preference data (prompt/chosen/rejected) |
| `data/processed/shp_dpo.jsonl` | SHP preference data |
| `data/processed/combined_dpo.jsonl` | Combined preference corpus |
| `data/processed/hhrlhf_pairwise.jsonl` | Pairwise records for reward model training |
| `data/processed/hhrlhf_sft.jsonl` | Prompt→response SFT examples |
| `data/processed/hhrlhf_prompts.jsonl` | Prompt list for PPO sampling |

See `data/README.md` for licensing notes and dataset provenance.

---

## Configuration Files

- `configs/model.yaml`: Base model choice, tokenizer, LoRA/QLoRA, precision, gradient checkpointing, and quantization knobs.
- `configs/train_*.yaml`: Hyperparameters for each stage, all overridable from the CLI.
- `configs/accelerate_config.yaml`: Example single-GPU accelerate config.
- `configs/ds_zero3_config.json`: Optional DeepSpeed ZeRO-3 template.

All training scripts support:

- `--config` to load a YAML configuration.
- `--model` to choose a model YAML.
- `--data` / `--dataset_path` to override data locations.
- `--output_dir` to change the artifact directory.
- `--param key=value` overrides for ad-hoc adjustments.

---

## Minimal DPO Run

Default configuration targets `Qwen/Qwen2-0.5B` with QLoRA and bfloat16, fitting on a single 24 GB GPU.

```bash
python dpo/run_dpo.py \
  --config configs/train_dpo.yaml \
  --model configs/model.yaml \
  --data data/processed/hhrlhf_dpo.jsonl \
  --output_dir runs/dpo_minimal
```

Steps performed:

1. Load the base model with 4-bit quantization and LoRA adapters.
2. Ingest preference samples and optional eval split.
3. Train using TRL `DPOTrainer` (`beta=0.1`, `reference_free=true`).
4. Save adapters/tokenizer, logs, configs, and metrics under `runs/dpo_minimal/`.

Switching base models is as simple as editing `configs/model.yaml` or adding `--param model.base_model=...`.

---

## Full PPO Walkthrough

### 1. SFT (LoRA/QLoRA)

```bash
python sft/run_sft.py --config configs/train_sft.yaml --model configs/model.yaml --output_dir runs/sft_ckpt
```

- Consumes `data/processed/hhrlhf_sft.jsonl` (prompt→response pairs).
- Uses TRL `SFTTrainer` with optional packing, gradient checkpointing, and bf16.
- Outputs LoRA adapters (or full weights) under `runs/sft_ckpt/`.

### 2. Reward Model Training

```bash
python rm/run_rm_train.py --config configs/train_rm.yaml --data data/processed/hhrlhf_pairwise.jsonl --output_dir runs/rm_ckpt
```

- Implements pairwise logistic loss with `AutoModelForSequenceClassification(num_labels=1)`.
- Custom `PairwiseRewardTrainer` computes score margins and aggregates metrics.
- `metrics.json` stores accuracy, AUC, and sample counts.

Inference/scoring helper:

```bash
python rm/run_rm_infer.py --model_dir runs/rm_ckpt --data data/processed/hhrlhf_pairwise.jsonl --out runs/rm_scores.jsonl
```

### 3. PPO Training

```bash
python ppo/run_ppo.py \
  --config configs/train_ppo.yaml \
  --model configs/model.yaml \
  --policy_ckpt runs/sft_ckpt \
  --reward_ckpt runs/rm_ckpt \
  --output_dir runs/ppo_ckpt
```

- Relies on TRL `PPOTrainer`, KL penalty, reward shaping, and repetition control.
- Samples prompts from `data/processed/hhrlhf_prompts.jsonl` each batch.
- Logs rollout statistics (reward, KL, length) to `metrics.json`.

---

## Evaluation & Reporting

### RewardBench

```bash
python eval/rewardbench_runner.py --model_dir runs/dpo_minimal --out runs/rewardbench.csv
```

- Uses log-likelihood comparisons to evaluate preference accuracy.
- Produces both CSV and Markdown summaries.
- On download failure, the script prints instructions for manual placement.

### Simple Task Sanity Checks

```bash
python eval/simple_tasks_eval.py --model_dir runs/dpo_minimal --out runs/simple_eval.md
```

- Covers basic refusal, helpfulness, and brevity tasks.
- Outputs Markdown and JSON results under `runs/<timestamp>/eval/`.

---

## Logging & Reproducibility

- `utils/logging.py` unifies stdout and file logging, with optional Weights & Biases integration via `.env`.
- All training scripts save `run_config.yaml`, `metrics.json`, and representative samples in the output directory.
- `utils/seed.py` enforces deterministic seeds for Python, NumPy, and PyTorch.
- Git commit hashes are recorded when available to ease experiment tracking.

---

## FAQ

**Q1. Out-of-memory errors?**  
- Reduce per-device batch size or increase `gradient_accumulation_steps`.  
- Ensure QLoRA + 4-bit quantization is enabled.  
- Switch to a smaller backbone such as `TinyLlama/TinyLlama-1.1B-Chat-v1.0`.  
- Decrease generation length (`max_new_tokens`) or disable sampling.

**Q2. FlashAttention/xFormers unavailable?**  
- Defaults to `auto`; lack of support is silently ignored.  
- Disable explicitly with `--param model.use_flash_attention=false`.  
- Install `flash-attn` or `xformers` before enabling if the hardware supports them.

**Q3. Dataset download failures or corruption?**  
- Use a regional mirror or manual download.  
- Drop raw files into `data/raw/` and point the script via `--param data.local_dir=/path`.  
- Conversion checks field completeness before writing JSONL and reports problems.

**Q4. transformers/trl API differences on newer versions?**  
- Repo targets `transformers>=4.39,<4.42` and `trl>=0.8.6,<0.9`.  
- On 4.42+, `DPOTrainer` may expect a `DPOConfig`; import `from trl import DPOConfig` and pass `config=DPOConfig(beta=...)`.  
- `SFTTrainer` options such as `packing` may be renamed; consult the latest TRL docs.

**Q5. How do I add custom data or templates?**  
- Drop a converter script into `data/converters/` that outputs the shared schema.  
- Extend `templates/chat_template.py` with new roles or system instructions.  
- Update YAML configs (or `--param`) to point to your new datasets or template options.

---

## Experiment Log Template

```
# Task: ____________________________________________
# Date: ____________________________________________
# Hardware: ________________________________________
# Code commit: git commit ___________________________

| Stage | Config | Key Hyperparameters | Time | Best Metric |
| ----- | ------ | ------------------- | ---- | ----------- |
| SFT   | configs/train_sft.yaml | lr=?, batch=?, epochs=? | | |
| RM    | configs/train_rm.yaml | lr=?, max_len=?, eval_auc=? | | |
| PPO   | configs/train_ppo.yaml | target_kl=?, gamma=?, steps=? | | |
| DPO   | configs/train_dpo.yaml | beta=?, epochs=?, max_len=? | | |

Notes:
- 
- 

Evaluation:
- RewardBench: ________
- Simple Tasks: ________
- Human review link: ________
```

---

## References

- [TRL (Transformer Reinforcement Learning)](https://github.com/huggingface/trl)
- [Anthropic HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf)
- [Stanford SHP](https://huggingface.co/datasets/stanfordnlp/SHP)
- [RewardBench](https://huggingface.co/datasets/openbmb/reward-bench)
- Qwen, Meta LLaMA, OpenBMB, and the broader open-source alignment community

> This project is for research and education only. Respect dataset and model licenses, and apply safety filters appropriate to your deployment context.

"""
PPO training script wiring together policy, reference, and reward models.

Author: peiyan yang
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import typer
import yaml
from datasets import load_dataset
from rich.console import Console
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
from trl import PPOConfig, PPOTrainer

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from utils import io as io_utils  # noqa: E402
from utils import logging as logging_utils  # noqa: E402
from utils import metrics as metrics_utils  # noqa: E402
from utils import seed as seed_utils  # noqa: E402

console = Console()
app = typer.Typer(help="Run PPO alignment using trained SFT and reward checkpoints.")


def _load_prompts(cfg: Dict, seed: int):
    path = Path(cfg["data"]["prompts_path"])
    dataset = load_dataset("json", data_files=str(path), split="train")
    if cfg["data"].get("shuffle", False):
        dataset = dataset.shuffle(seed=seed)
    sample_size = cfg["data"].get("sample_size")
    if sample_size:
        dataset = dataset.select(range(min(sample_size, len(dataset))))
    return dataset


def _build_tokenizer(model_cfg: io_utils.ModelConfig):
    name = model_cfg.tokenizer_name or model_cfg.base_model
    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=model_cfg.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.sep_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = model_cfg.tokenizer.truncation_side
    return tokenizer


def _prepare_policy(model_cfg: io_utils.ModelConfig, ckpt: Path):
    tokenizer = _build_tokenizer(model_cfg)
    console.log(f"Loading policy from {ckpt}")
    model = AutoModelForCausalLM.from_pretrained(ckpt, trust_remote_code=model_cfg.trust_remote_code)
    if model_cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    return model, tokenizer


def _prepare_reward(model_cfg: io_utils.ModelConfig, ckpt: Path, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=model_cfg.trust_remote_code)
    reward_model = AutoModelForSequenceClassification.from_pretrained(ckpt)
    reward_model.to(device)
    reward_model.eval()
    return reward_model, tokenizer


@app.command()
def main(
    config: Path = typer.Option(Path("configs/train_ppo.yaml"), help="Training configuration YAML."),
    model: Path = typer.Option(Path("configs/model.yaml"), help="Model configuration YAML."),
    policy_ckpt: Path = typer.Option(..., exists=True, file_okay=False, help="SFT policy checkpoint directory."),
    reward_ckpt: Path = typer.Option(..., exists=True, file_okay=False, help="Reward model checkpoint directory."),
    output_dir: Optional[Path] = typer.Option(None, help="Override output directory."),
    param: Optional[list[str]] = typer.Option(None, help="Override config values like key=value."),
) -> None:
    train_cfg = io_utils.read_yaml(config)
    model_cfg = io_utils.load_model_config(model)
    if output_dir:
        train_cfg["training"]["output_dir"] = str(output_dir)
    if param:
        io_utils.apply_overrides(train_cfg, param)

    seed = train_cfg.get("seed", train_cfg["ppo"].get("seed", 42))
    seed_utils.seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log_dir = Path(train_cfg["training"]["output_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging_utils.get_logger("ppo", log_dir / "train.log")
    logger.info("Starting PPO training.")

    prompt_dataset = _load_prompts(train_cfg, seed)
    policy_model, tokenizer = _prepare_policy(model_cfg, policy_ckpt)
    ref_model = AutoModelForCausalLM.from_pretrained(policy_ckpt, trust_remote_code=model_cfg.trust_remote_code)
    reward_model, reward_tokenizer = _prepare_reward(model_cfg, reward_ckpt, device)

    ppo_config = PPOConfig(
        model_name=policy_ckpt,
        learning_rate=train_cfg["ppo"].get("learning_rate", 1e-5),
        batch_size=train_cfg["ppo"]["batch_size"],
        mini_batch_size=train_cfg["ppo"]["mini_batch_size"],
        gradient_accumulation_steps=train_cfg["training"]["gradient_accumulation_steps"],
        ppo_epochs=train_cfg["ppo"]["ppo_epochs"],
        target_kl=train_cfg["ppo"]["target_kl"],
        adap_kl_ctrl=train_cfg["ppo"].get("adap_kl_ctrl", True),
        init_kl_coef=train_cfg["ppo"].get("init_kl_coef", 0.1),
        gamma=train_cfg["ppo"].get("gamma", 1.0),
        lam=train_cfg["ppo"].get("lam", 0.95),
        cliprange=train_cfg["ppo"].get("cliprange", 0.2),
        vf_coef=train_cfg["ppo"].get("vf_coef", 1.0),
        seed=seed,
    )

    trainer = PPOTrainer(
        config=ppo_config,
        model=policy_model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        dataset=prompt_dataset,
    )

    generation_cfg = train_cfg["generation"]
    if generation_cfg.get("pad_token_id") is None:
        generation_cfg["pad_token_id"] = tokenizer.pad_token_id
    pad_id = generation_cfg["pad_token_id"]

    rewards_log: List[Dict[str, float]] = []
    for epoch in range(train_cfg["ppo"]["ppo_epochs"]):
        logger.info(f"Epoch {epoch + 1}/{train_cfg['ppo']['ppo_epochs']}")
        for step, batch in enumerate(trainer.dataloader):
            queries = batch["input_ids"]
            query_tensors = [torch.tensor(q).to(device) for q in queries]
            response_tensors = []
            response_texts = []
            for query in query_tensors:
                gen = trainer.generate(query.unsqueeze(0), **generation_cfg)
                response = gen[0][query.size(0) :]
                response_tensors.append(response)
                response_text = tokenizer.decode(response, skip_special_tokens=True)
                response_texts.append(response_text)

            rewards = []
            with torch.no_grad():
                for prompt_ids, response in zip(query_tensors, response_tensors):
                    full = torch.cat([prompt_ids, response])
                    text = tokenizer.decode(full, skip_special_tokens=False)
                    rm_inputs = reward_tokenizer(
                        text,
                        return_tensors="pt",
                        truncation=True,
                        max_length=train_cfg["generation"]["max_new_tokens"] + prompt_ids.size(0),
                    )
                    rm_inputs = {k: v.to(device) for k, v in rm_inputs.items()}
                    score = reward_model(**rm_inputs).logits.squeeze().item()
                    rewards.append(score)

            stats = trainer.step(query_tensors, response_tensors, rewards)
            trainer.log_stats(stats, batch, rewards)
            rewards_log.append(
                {
                    "epoch": epoch,
                    "step": step,
                    "mean_reward": float(sum(rewards) / len(rewards)),
                    "mean_length": float(sum(len(t) for t in response_tensors) / len(response_tensors)),
                    "kl": float(stats["ppo/kl"]),
                }
            )

        policy_model.save_pretrained(log_dir / f"epoch_{epoch}")
        tokenizer.save_pretrained(log_dir / f"epoch_{epoch}")

    metrics_path = log_dir / "metrics.json"
    metrics_path.write_text(json.dumps(rewards_log, indent=2), encoding="utf-8")
    (log_dir / "run_config.yaml").write_text(yaml.safe_dump(train_cfg), encoding="utf-8")
    logger.info("PPO training completed.")


if __name__ == "__main__":
    app()

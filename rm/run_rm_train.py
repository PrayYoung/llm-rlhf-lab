"""
Train a reward model using pairwise preference data.

Author: peiyan yang
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import typer
import yaml
from datasets import load_dataset
from rich.console import Console
from torch.nn import functional as F
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from utils import io as io_utils  # noqa: E402
from utils import logging as logging_utils  # noqa: E402
from utils import metrics as metrics_utils  # noqa: E402
from utils import seed as seed_utils  # noqa: E402

console = Console()
app = typer.Typer(help="Train a reward model with pairwise cross-entropy loss.")


class PairwiseCollator:
    """Collate pairwise preference data."""

    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, features):
        prompts = [f["prompt"] for f in features]
        chosen = [f["prompt"] + f["chosen"] for f in features]
        rejected = [f["prompt"] + f["rejected"] for f in features]

        chosen_inputs = self.tokenizer(
            chosen,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        rejected_inputs = self.tokenizer(
            rejected,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        batch = {
            "chosen_input_ids": chosen_inputs["input_ids"],
            "chosen_attention_mask": chosen_inputs["attention_mask"],
            "rejected_input_ids": rejected_inputs["input_ids"],
            "rejected_attention_mask": rejected_inputs["attention_mask"],
        }
        return batch


class PairwiseRewardTrainer(Trainer):
    """Custom trainer computing pairwise logistic loss."""

    def compute_loss(self, model, inputs, return_outputs=False):
        chosen_outputs = model(
            input_ids=inputs["chosen_input_ids"],
            attention_mask=inputs["chosen_attention_mask"],
        )
        rejected_outputs = model(
            input_ids=inputs["rejected_input_ids"],
            attention_mask=inputs["rejected_attention_mask"],
        )
        chosen_scores = chosen_outputs.logits.view(-1)
        rejected_scores = rejected_outputs.logits.view(-1)
        diff = chosen_scores - rejected_scores
        loss = -F.logsigmoid(diff).mean()
        if return_outputs:
            return loss, {
                "chosen_scores": chosen_scores.detach(),
                "rejected_scores": rejected_scores.detach(),
            }
        return loss


def _load_configs(
    config_path: Path,
    model_config_path: Path,
) -> tuple[Dict, io_utils.ModelConfig]:
    train_cfg = io_utils.read_yaml(config_path)
    model_cfg = io_utils.load_model_config(model_config_path)
    return train_cfg, model_cfg


def _prepare_dataset(cfg: Dict, seed: int):
    data_path = Path(cfg["data"]["path"])
    dataset = load_dataset("json", data_files=str(data_path), split="train")
    if cfg["data"].get("shuffle", False):
        dataset = dataset.shuffle(seed=seed)
    eval_split = cfg["data"].get("eval_split", 0.0) or 0.0
    if 0.0 < eval_split < 1.0:
        dataset = dataset.train_test_split(test_size=eval_split, seed=seed)
        train_dataset = dataset["train"]
        eval_dataset = dataset["test"]
    else:
        train_dataset = dataset
        eval_dataset = None
    return train_dataset, eval_dataset


def _build_tokenizer(model_cfg: io_utils.ModelConfig):
    tokenizer_name = model_cfg.tokenizer_name or model_cfg.base_model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=model_cfg.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.sep_token
    tokenizer.padding_side = model_cfg.tokenizer.padding_side
    tokenizer.truncation_side = model_cfg.tokenizer.truncation_side
    return tokenizer


@app.command()
def main(
    config: Path = typer.Option(Path("configs/train_rm.yaml"), help="Training configuration YAML."),
    model: Path = typer.Option(Path("configs/model.yaml"), help="Model configuration YAML."),
    data: Optional[Path] = typer.Option(None, help="Override dataset path."),
    output_dir: Optional[Path] = typer.Option(None, help="Override output directory."),
    param: Optional[list[str]] = typer.Option(None, help="Override config values via key=value."),
) -> None:
    train_cfg, model_cfg = _load_configs(config, model)
    if data:
        train_cfg["data"]["path"] = str(data)
    if output_dir:
        train_cfg["training"]["output_dir"] = str(output_dir)
    if param:
        io_utils.apply_overrides(train_cfg, param)

    seed = train_cfg.get("seed", 42)
    seed_utils.seed_everything(seed)

    log_dir = Path(train_cfg["training"]["output_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging_utils.get_logger("rm", log_dir / "train.log")

    train_dataset, eval_dataset = _prepare_dataset(train_cfg, seed)
    tokenizer = _build_tokenizer(model_cfg)

    model_kwargs = io_utils.build_model_kwargs(model_cfg)
    model_kwargs.pop("quantization_config", None)
    model_kwargs["num_labels"] = 1
    console.log(f"Loading reward model backbone: {model_cfg.base_model}")
    model = AutoModelForSequenceClassification.from_pretrained(model_cfg.base_model, **model_kwargs)
    if model_cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    training_args = TrainingArguments(
        output_dir=train_cfg["training"]["output_dir"],
        learning_rate=train_cfg["training"]["learning_rate"],
        per_device_train_batch_size=train_cfg["training"]["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["training"]["gradient_accumulation_steps"],
        num_train_epochs=train_cfg["training"]["num_train_epochs"],
        max_steps=train_cfg["training"].get("max_steps", -1),
        logging_steps=train_cfg["training"]["logging_steps"],
        save_strategy=train_cfg["training"]["save_strategy"],
        save_steps=train_cfg["training"]["save_steps"],
        evaluation_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=train_cfg["training"].get("eval_steps"),
        warmup_ratio=train_cfg["training"]["warmup_ratio"],
        weight_decay=train_cfg["training"].get("weight_decay", 0.0),
        fp16=train_cfg["training"].get("fp16", False),
        bf16=train_cfg["training"].get("bf16", False),
        gradient_checkpointing=train_cfg["training"].get("gradient_checkpointing", True),
        dataloader_num_workers=train_cfg["training"].get("dataloader_num_workers", 0),
        report_to=train_cfg["training"].get("report_to", []),
    )

    collator = PairwiseCollator(tokenizer, max_length=train_cfg["training"]["max_length"])
    trainer = PairwiseRewardTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
    )

    logger.info("Starting reward model training.")
    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(training_args.output_dir)

    metrics = {}
    if eval_dataset is not None:
        eval_metrics = metrics_utils.evaluate_reward_model(model, tokenizer, eval_dataset, collator.max_length)
        metrics.update(eval_metrics)
        logger.info(f"Evaluation metrics: {eval_metrics}")

    metrics_path = Path(training_args.output_dir) / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (Path(training_args.output_dir) / "run_config.yaml").write_text(yaml.safe_dump(train_cfg), encoding="utf-8")
    logger.info("Reward model training completed.")


if __name__ == "__main__":
    app()

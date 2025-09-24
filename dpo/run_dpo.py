"""
Direct Preference Optimization training entry.

Author: peiyan yang
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Optional

import typer
import yaml
from datasets import load_dataset
from rich.console import Console
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import DPOTrainer

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from utils import io as io_utils  # noqa: E402
from utils import logging as logging_utils  # noqa: E402
from utils import seed as seed_utils  # noqa: E402

console = Console()
app = typer.Typer(help="Run DPO training with shared configuration.")


def _prepare_dataset(cfg: Dict, seed: int):
    path = Path(cfg["data"]["path"])
    dataset = load_dataset("json", data_files=str(path), split="train")
    if cfg["data"].get("shuffle", False):
        dataset = dataset.shuffle(seed=seed)
    eval_split = cfg["data"].get("eval_split", 0.0) or 0.0
    if 0.0 < eval_split < 1.0:
        dataset = dataset.train_test_split(test_size=eval_split, seed=seed)
        return dataset["train"], dataset["test"]
    return dataset, None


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
    config: Path = typer.Option(Path("configs/train_dpo.yaml"), help="Training configuration YAML."),
    model: Path = typer.Option(Path("configs/model.yaml"), help="Model configuration YAML."),
    data: Optional[Path] = typer.Option(None, help="Override dataset path."),
    output_dir: Optional[Path] = typer.Option(None, help="Override output directory."),
    param: Optional[list[str]] = typer.Option(None, help="Override config values via key=value."),
) -> None:
    train_cfg = io_utils.read_yaml(config)
    model_cfg = io_utils.load_model_config(model)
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
    logger = logging_utils.get_logger("dpo", log_dir / "train.log")
    logger.info("Starting DPO training.")

    train_dataset, eval_dataset = _prepare_dataset(train_cfg, seed)
    tokenizer = _build_tokenizer(model_cfg)

    model_kwargs = io_utils.build_model_kwargs(model_cfg)
    model = AutoModelForCausalLM.from_pretrained(model_cfg.base_model, **model_kwargs)
    if model_cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    model = io_utils.maybe_prepare_peft(model, model_cfg)
    ref_model = None
    if not train_cfg["dpo"].get("reference_free", False):
        ref_model = AutoModelForCausalLM.from_pretrained(model_cfg.base_model, **model_kwargs)
        if model_cfg.gradient_checkpointing:
            ref_model.gradient_checkpointing_enable()

    training_args = TrainingArguments(
        output_dir=train_cfg["training"]["output_dir"],
        per_device_train_batch_size=train_cfg["training"]["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["training"]["gradient_accumulation_steps"],
        learning_rate=train_cfg["training"]["learning_rate"],
        num_train_epochs=train_cfg["training"]["num_train_epochs"],
        warmup_ratio=train_cfg["training"]["warmup_ratio"],
        lr_scheduler_type=train_cfg["training"]["lr_scheduler_type"],
        weight_decay=train_cfg["training"].get("weight_decay", 0.0),
        logging_steps=train_cfg["training"]["logging_steps"],
        save_strategy=train_cfg["training"]["save_strategy"],
        save_steps=train_cfg["training"]["save_steps"],
        evaluation_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=train_cfg["training"].get("eval_steps"),
        bf16=train_cfg["training"].get("bf16", False),
        fp16=train_cfg["training"].get("fp16", False),
        gradient_checkpointing=train_cfg["training"].get("gradient_checkpointing", True),
        max_steps=train_cfg["training"].get("max_steps", -1),
        report_to=train_cfg["training"].get("report_to", []),
        dataloader_num_workers=train_cfg["training"].get("dataloader_num_workers", 0),
    )

    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=training_args,
        beta=train_cfg["dpo"]["beta"],
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        max_length=train_cfg["training"]["max_length"],
        max_prompt_length=train_cfg["training"]["max_prompt_length"],
        label_smoothing=train_cfg["dpo"].get("label_smoothing", 0.0),
        loss_type=train_cfg["dpo"].get("loss_type", "sigmoid"),
    )

    logger.info("Commencing training loop.")
    dpo_trainer.train()
    dpo_trainer.save_model()
    tokenizer.save_pretrained(training_args.output_dir)

    run_config_path = Path(training_args.output_dir) / "run_config.yaml"
    run_config_path.write_text(yaml.safe_dump(train_cfg), encoding="utf-8")
    metrics = dpo_trainer.state.log_history
    metrics_path = Path(training_args.output_dir) / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("DPO training finished successfully.")


if __name__ == "__main__":
    app()

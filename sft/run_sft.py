"""
Supervised fine-tuning entry point using TRL's SFTTrainer.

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
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from utils import io as io_utils  # noqa: E402
from utils import logging as logging_utils  # noqa: E402
from utils import seed as seed_utils  # noqa: E402

console = Console()
app = typer.Typer(help="Run supervised fine-tuning with LoRA/QLoRA.")


def _load_configs(
    config_path: Path,
    model_config_path: Path,
) -> tuple[Dict, io_utils.ModelConfig]:
    train_cfg = io_utils.read_yaml(config_path)
    model_cfg = io_utils.load_model_config(model_config_path)
    return train_cfg, model_cfg


def _prepare_dataset(cfg: Dict, seed: int) -> tuple:
    data_path = Path(cfg["data"]["path"])
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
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


def _create_model(model_cfg: io_utils.ModelConfig):
    console.log(f"Loading base model: {model_cfg.base_model}")
    kwargs = io_utils.build_model_kwargs(model_cfg)
    model = AutoModelForCausalLM.from_pretrained(model_cfg.base_model, **kwargs)
    if model_cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    return model


def _maybe_apply_lora(model, model_cfg: io_utils.ModelConfig):
    if model_cfg.lora and model_cfg.lora.enabled:
        from peft import LoraConfig, get_peft_model

        lora_cfg = model_cfg.lora
        peft_config = LoraConfig(
            r=lora_cfg.r,
            lora_alpha=lora_cfg.alpha,
            lora_dropout=lora_cfg.dropout,
            bias=lora_cfg.bias,
            target_modules=lora_cfg.target_modules or None,
            task_type=lora_cfg.task_type,
        )
        console.log("Applying LoRA adapters.")
        return get_peft_model(model, peft_config)
    return model


def _build_tokenizer(model_cfg: io_utils.ModelConfig):
    tokenizer_name = model_cfg.tokenizer_name or model_cfg.base_model
    console.log(f"Loading tokenizer: {tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=model_cfg.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.sep_token
    tokenizer.padding_side = model_cfg.tokenizer.padding_side
    tokenizer.truncation_side = model_cfg.tokenizer.truncation_side
    return tokenizer


@app.command()
def main(
    config: Path = typer.Option(Path("configs/train_sft.yaml"), help="Training configuration YAML."),
    model: Path = typer.Option(Path("configs/model.yaml"), help="Model configuration YAML."),
    output_dir: Optional[Path] = typer.Option(None, help="Override output directory."),
    data: Optional[Path] = typer.Option(None, help="Override dataset path."),
    param: Optional[list[str]] = typer.Option(None, help="Override config values like key=value."),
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
    logger = logging_utils.get_logger("sft", log_dir / "train.log")
    logger.info("Starting SFT training.")

    train_dataset, eval_dataset = _prepare_dataset(train_cfg, seed)

    model = _create_model(model_cfg)
    model = _maybe_apply_lora(model, model_cfg)
    tokenizer = _build_tokenizer(model_cfg)

    formatting_prompt_field = train_cfg["data"].get("prompt_field", "prompt")
    formatting_resp_field = train_cfg["data"].get("response_field", "response")

    def formatting_func(batch):
        prompt = batch.get(formatting_prompt_field, "")
        response = batch.get(formatting_resp_field) or batch.get("chosen", "")
        text = prompt + response
        return text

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
        evaluation_strategy="steps" if train_cfg["training"].get("eval_steps") else "no",
        eval_steps=train_cfg["training"].get("eval_steps"),
        warmup_ratio=train_cfg["training"]["warmup_ratio"],
        weight_decay=train_cfg["training"]["weight_decay"],
        fp16=train_cfg["training"].get("fp16", False),
        bf16=train_cfg["training"].get("bf16", False),
        gradient_checkpointing=train_cfg["training"].get("gradient_checkpointing", True),
        dataloader_num_workers=train_cfg["training"].get("dataloader_num_workers", 0),
        report_to=train_cfg["training"].get("report_to", []),
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        formatting_func=formatting_func,
        max_seq_length=train_cfg["training"]["max_seq_length"],
        packing=train_cfg["training"].get("packing", False),
    )

    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(training_args.output_dir)

    run_config_path = Path(training_args.output_dir) / "run_config.yaml"
    run_config_path.write_text(yaml.safe_dump(train_cfg), encoding="utf-8")
    logger.info("Training finished.")
    trainer.log_metrics("train", trainer.state.log_history[-1] if trainer.state.log_history else {})
    trainer.save_metrics("train", {"train_steps": trainer.state.global_step})
    logger.info(f"Artifacts saved to {training_args.output_dir}")


if __name__ == "__main__":
    app()

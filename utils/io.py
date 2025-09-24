"""
I/O helpers and configuration utilities.

Author: peiyan yang
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch
import yaml
from pydantic import BaseModel, Field


def read_yaml(path: Path) -> Dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_yaml(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def apply_overrides(config: Dict[str, Any], overrides: Iterable[str]) -> None:
    for override in overrides:
        if "=" not in override:
            continue
        key, value = override.split("=", 1)
        target = config
        parts = key.split(".")
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        try:
            parsed_value = json.loads(value)
        except json.JSONDecodeError:
            parsed_value = value
        target[parts[-1]] = parsed_value


class TokenizerConfig(BaseModel):
    padding_side: str = "left"
    truncation_side: str = "right"
    add_eos_token: bool = True
    eos_token: str = "</s>"


class QuantizationConfig(BaseModel):
    load_in_4bit: bool = True
    load_in_8bit: bool = False
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"
    llm_int8_threshold: float = 6.0


class LoRAConfig(BaseModel):
    enabled: bool = True
    use_qlora: bool = True
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    bias: str = "none"
    target_modules: Optional[List[str]] = None
    task_type: str = "CAUSAL_LM"


class ModelConfig(BaseModel):
    base_model: str
    tokenizer_name: Optional[str] = None
    revision: Optional[str] = None
    torch_dtype: str = "bfloat16"
    trust_remote_code: bool = True
    use_flash_attention: Optional[str | bool] = "auto"
    gradient_checkpointing: bool = True
    quantization: QuantizationConfig = Field(default_factory=QuantizationConfig)
    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    tokenizer: TokenizerConfig = Field(default_factory=TokenizerConfig)


def load_model_config(path: Path) -> ModelConfig:
    return ModelConfig(**read_yaml(path))


def _resolve_dtype(dtype: str):
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    return mapping.get(dtype.lower(), torch.float32)


def build_model_kwargs(model_cfg: ModelConfig) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "trust_remote_code": model_cfg.trust_remote_code,
    }
    if model_cfg.revision:
        kwargs["revision"] = model_cfg.revision
    dtype = _resolve_dtype(model_cfg.torch_dtype)
    kwargs["torch_dtype"] = dtype
    qconf = model_cfg.quantization
    if qconf.load_in_4bit or qconf.load_in_8bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=qconf.load_in_4bit,
            load_in_8bit=qconf.load_in_8bit,
            bnb_4bit_use_double_quant=qconf.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=_resolve_dtype(qconf.bnb_4bit_compute_dtype),
            bnb_4bit_quant_type=qconf.bnb_4bit_quant_type,
        )
    return kwargs


def maybe_prepare_peft(model, model_cfg: ModelConfig):
    if not model_cfg.lora.enabled:
        return model
    from peft import LoraConfig, get_peft_model

    lora_cfg = model_cfg.lora
    config = LoraConfig(
        r=lora_cfg.r,
        lora_alpha=lora_cfg.alpha,
        lora_dropout=lora_cfg.dropout,
        bias=lora_cfg.bias,
        target_modules=lora_cfg.target_modules or None,
        task_type=lora_cfg.task_type,
    )
    return get_peft_model(model, config)

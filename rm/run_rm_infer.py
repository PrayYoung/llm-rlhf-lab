"""
Run reward model inference on preference samples.

Author: peiyan yang
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import typer
from datasets import load_dataset
from rich.console import Console
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from utils import metrics as metrics_utils  # noqa: E402

console = Console()
app = typer.Typer(help="Score preference samples with a trained reward model.")


@app.command()
def main(
    model_dir: Path = typer.Option(..., exists=True, file_okay=False, help="Reward model checkpoint directory."),
    data: Path = typer.Option(..., exists=True, file_okay=True, help="JSONL with prompt/chosen/rejected."),
    out: Path = typer.Option(Path("runs/rm_scores.jsonl"), help="Output JSONL file."),
    batch_size: int = typer.Option(4, help="Batch size during scoring."),
    max_length: int = typer.Option(2048, help="Maximum sequence length."),
    device: str = typer.Option("cuda" if torch.cuda.is_available() else "cpu", help="Device to run inference on."),
) -> None:
    console.log(f"Loading reward model from {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    dataset = load_dataset("json", data_files=str(data), split="train")

    results = []
    for i in range(0, len(dataset), batch_size):
        batch = dataset[i : i + batch_size]
        prompts = [sample["prompt"] for sample in batch]
        chosen_texts = [sample["prompt"] + sample["chosen"] for sample in batch]
        rejected_texts = [sample["prompt"] + sample["rejected"] for sample in batch]

        chosen_inputs = tokenizer(
            chosen_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        rejected_inputs = tokenizer(
            rejected_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            chosen_scores = model(**chosen_inputs).logits.view(-1).cpu().tolist()
            rejected_scores = model(**rejected_inputs).logits.view(-1).cpu().tolist()

        for sample, c_score, r_score in zip(batch, chosen_scores, rejected_scores):
            results.append(
                {
                    "prompt": sample["prompt"],
                    "chosen": sample["chosen"],
                    "rejected": sample["rejected"],
                    "chosen_score": c_score,
                    "rejected_score": r_score,
                    "margin": c_score - r_score,
                }
            )

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    console.log(f"Saved scores to {out}")

    summary = metrics_utils.summarize_reward_scores(results)
    console.log(f"Summary: {summary}")

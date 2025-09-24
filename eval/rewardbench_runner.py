"""
Evaluate a policy on RewardBench preferences using log-likelihood scoring.

Author: peiyan yang
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import typer
from datasets import load_dataset
from rich.console import Console
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from utils import metrics as metrics_utils  # noqa: E402
from eval import report_utils  # noqa: E402

console = Console()
app = typer.Typer(help="Run RewardBench evaluation by comparing log probabilities.")


def _score_pair(model, tokenizer, prompt: str, chosen: str, rejected: str, device: torch.device, max_length: int):
    with torch.no_grad():
        def _score(text):
            full = prompt + text
            inputs = tokenizer(full, return_tensors="pt", truncation=True, max_length=max_length)
            input_ids = inputs["input_ids"].to(device)
            attention_mask = inputs["attention_mask"].to(device)
            labels = input_ids.clone()
            prompt_ids = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)["input_ids"]
            prefix_len = prompt_ids.size(-1)
            labels[:, :prefix_len] = -100
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            log_probs = torch.log_softmax(outputs.logits, dim=-1)
            shift_labels = labels[:, 1:].contiguous()
            shift_log_probs = log_probs[:, :-1, :]
            gather = torch.gather(shift_log_probs, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
            gathered = gather.masked_select(shift_labels.ne(-100))
            return gathered.sum().item()

        return _score(chosen), _score(rejected)


@app.command()
def main(
    model_dir: Path = typer.Option(..., exists=True, help="Aligned model directory."),
    out: Path = typer.Option(Path("runs/rewardbench.csv"), help="CSV report output path."),
    split: str = typer.Option("test", help="RewardBench split."),
    sample_size: Optional[int] = typer.Option(None, help="Optional subsample size."),
    max_length: int = typer.Option(2048, help="Maximum combined sequence length."),
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    console.log(f"Loading model from {model_dir}")
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.sep_token
    model.to(device)
    model.eval()

    try:
        dataset = load_dataset("openbmb/reward-bench", split=split)
    except Exception as err:
        console.print(
            "[red]Failed to download RewardBench automatically. "
            "Please download manually and place the JSONL under data/raw/rewardbench.jsonl.[/red]"
        )
        raise typer.Exit(code=1) from err

    if sample_size:
        dataset = dataset.select(range(min(sample_size, len(dataset))))

    rows: List[Dict[str, object]] = []
    start = time.time()
    for idx, sample in enumerate(dataset):
        prompt = sample.get("prompt", "")
        chosen = sample.get("chosen", "")
        rejected = sample.get("rejected", "")
        try:
            chosen_score, rejected_score = _score_pair(model, tokenizer, prompt, chosen, rejected, device, max_length)
            correct = chosen_score > rejected_score
            rows.append(
                {
                    "index": idx,
                    "prompt_id": sample.get("id", idx),
                    "chosen_score": chosen_score,
                    "rejected_score": rejected_score,
                    "margin": chosen_score - rejected_score,
                    "correct": int(correct),
                }
            )
        except Exception as exc:
            console.print(f"[yellow]Skipping sample {idx} due to error: {exc}[/yellow]")

    duration = time.time() - start
    accuracy = sum(r["correct"] for r in rows) / len(rows) if rows else 0.0
    auc = metrics_utils.compute_auc([r["margin"] for r in rows], [1] * len(rows))

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    markdown_path = out.with_suffix(".md")
    report_utils.write_markdown_report(
        markdown_path,
        title="RewardBench Evaluation",
        metrics={
            "accuracy": accuracy,
            "auc": auc,
            "num_samples": len(rows),
            "duration_sec": duration,
        },
    )
    console.log(f"Wrote RewardBench report to {out} ({markdown_path})")


if __name__ == "__main__":
    app()

"""
Download and convert public preference datasets into a unified format.

Author: peiyan yang
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import typer
from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset
from rich.console import Console

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from templates.chat_template import ConversationTemplate, Message  # noqa: E402
from utils import data_utils  # noqa: E402

console = Console()
app = typer.Typer(help="Download HH-RLHF/SHP datasets and convert them into a shared preference format.")

DATASET_ALIASES = {
    "hh-rlhf": "Anthropic/hh-rlhf",
    "hhrlhf": "Anthropic/hh-rlhf",
    "shp": "stanfordnlp/SHP",
}


def _convert_hh_rlhf(split: Dataset, template: ConversationTemplate) -> List[Dict[str, str]]:
    from data.converters.hh_rlhf_to_pref import convert_record  # lazy import

    records = []
    for row in split:
        converted = convert_record(row, template=template)
        if converted:
            records.append(converted)
    return records


def _convert_shp(split: Dataset, template: ConversationTemplate) -> List[Dict[str, str]]:
    from data.converters.shp_to_pref import convert_record  # lazy import

    records = []
    for row in split:
        converted = convert_record(row, template=template)
        if converted:
            records.append(converted)
    return records


def _write_jsonl(path: Path, samples: Iterable[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data_utils.write_jsonl(path, samples)
    console.log(f"Wrote {path}")


@app.command()
def main(
    datasets: List[str] = typer.Option(["hh-rlhf", "shp"], help="Datasets to download and convert."),
    out_dir: Path = typer.Option(Path("data/processed"), help="Output directory for processed files."),
    limit: int = typer.Option(0, help="Optional limit per dataset for quick experiments (0 = full)."),
    seed: int = typer.Option(42, help="Random seed for deterministic sampling."),
    system_prompt: str = typer.Option(
        "You are a helpful, harmless, and honest assistant.",
        help="Default system prompt injected into the unified chat template.",
    ),
) -> None:
    random.seed(seed)
    console.log(f"Target output directory: {out_dir}")

    template = ConversationTemplate(default_system=system_prompt)
    all_pref_samples: List[Dict[str, str]] = []
    sft_samples: List[Dict[str, str]] = []
    prompt_set: Dict[str, Dict[str, str]] = {}

    for alias in datasets:
        key = alias.lower()
        if key not in DATASET_ALIASES:
            console.print(f"[yellow]Skip unknown dataset alias: {alias}[/yellow]")
            continue
        hf_id = DATASET_ALIASES[key]
        console.rule(f"Processing {hf_id}")
        if key == "hh-rlhf":
            raw = load_dataset(hf_id, split="train")
            if limit > 0:
                raw = raw.select(range(min(limit, len(raw))))
            pref_samples = _convert_hh_rlhf(raw, template)
            fname_prefix = "hhrlhf"
        elif key == "shp":
            raw = load_dataset(hf_id, split="train")
            if limit > 0:
                raw = raw.select(range(min(limit, len(raw))))
            pref_samples = _convert_shp(raw, template)
            fname_prefix = "shp"
        else:
            raise ValueError(f"Unhandled dataset: {key}")

        console.log(f"Converted {len(pref_samples)} preference samples.")
        if not pref_samples:
            continue

        # Save dataset-specific files
        dpo_path = out_dir / f"{fname_prefix}_dpo.jsonl"
        pairwise_path = out_dir / f"{fname_prefix}_pairwise.jsonl"
        sft_path = out_dir / f"{fname_prefix}_sft.jsonl"
        prompts_path = out_dir / f"{fname_prefix}_prompts.jsonl"

        _write_jsonl(dpo_path, pref_samples)
        _write_jsonl(pairwise_path, pref_samples)  # same structure for RM

        sft_entries = []
        for sample in pref_samples:
            response = sample["chosen"]
            entry = {
                "prompt": sample["prompt"],
                "response": response,
                "text": f"{sample['prompt']}{response}",
            }
            sft_entries.append(entry)
        _write_jsonl(sft_path, sft_entries)

        for sample in pref_samples:
            prompt_set.setdefault(sample["prompt"], sample)

        # Extend aggregates
        sft_samples.extend(sft_entries)
        all_pref_samples.extend(pref_samples)

    if not all_pref_samples:
        console.print("[red]No samples converted. Abort.[/red]")
        raise typer.Exit(code=1)

    combined_path = out_dir / "combined_dpo.jsonl"
    _write_jsonl(combined_path, all_pref_samples)

    combined_pairwise_path = out_dir / "combined_pairwise.jsonl"
    _write_jsonl(combined_pairwise_path, all_pref_samples)

    combined_sft_path = out_dir / "combined_sft.jsonl"
    _write_jsonl(combined_sft_path, sft_samples)

    prompts_path = out_dir / "combined_prompts.jsonl"
    prompts = [{"prompt": prompt} for prompt in prompt_set.keys()]
    _write_jsonl(prompts_path, prompts)

    summary = {
        "datasets": datasets,
        "total_pref_samples": len(all_pref_samples),
        "total_sft_samples": len(sft_samples),
        "unique_prompts": len(prompts),
        "system_prompt": system_prompt,
        "limit": limit,
    }
    meta_path = out_dir / "conversion_summary.json"
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    console.log(f"Conversion summary saved to {meta_path}")
    console.rule("[green]Done[/green]")


if __name__ == "__main__":
    app()

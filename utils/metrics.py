"""
Metrics helpers for reward models and evaluations.

Author: peiyan yang
"""
from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import torch


def evaluate_reward_model(model, tokenizer, dataset, max_length: int):
    rewards_correct = 0
    total = 0
    diffs: List[float] = []
    for sample in dataset:
        prompt = sample["prompt"]
        chosen = prompt + sample["chosen"]
        rejected = prompt + sample["rejected"]
        inputs_chosen = tokenizer(chosen, return_tensors="pt", truncation=True, max_length=max_length)
        inputs_rejected = tokenizer(rejected, return_tensors="pt", truncation=True, max_length=max_length)
        with torch.no_grad():
            chosen_score = model(**inputs_chosen).logits.item()
            rejected_score = model(**inputs_rejected).logits.item()
        if chosen_score > rejected_score:
            rewards_correct += 1
        diffs.append(chosen_score - rejected_score)
        total += 1
    accuracy = rewards_correct / max(total, 1)
    auc = compute_auc(diffs, [1] * len(diffs))
    return {"accuracy": accuracy, "auc": auc, "num_samples": total}


def summarize_reward_scores(results: Sequence[dict]) -> dict:
    margins = [row["margin"] for row in results]
    accuracy = sum(1 for row in results if row["margin"] > 0) / max(len(results), 1)
    return {
        "accuracy": accuracy,
        "mean_margin": float(np.mean(margins)) if margins else 0.0,
        "std_margin": float(np.std(margins)) if margins else 0.0,
        "num_samples": len(results),
    }


def compute_auc(margins: Iterable[float], labels: Iterable[int]) -> float:
    margins = np.array(list(margins))
    labels = np.array(list(labels))
    if len(margins) == 0:
        return 0.0
    order = np.argsort(margins)
    sorted_labels = labels[order]
    cum_pos = np.cumsum(sorted_labels)
    total_pos = cum_pos[-1]
    total_neg = len(labels) - total_pos
    if total_pos == 0 or total_neg == 0:
        return 0.5
    cum_neg = np.arange(1, len(labels) + 1) - cum_pos
    auc = (cum_pos * (total_neg - cum_neg)).sum() / (total_pos * total_neg)
    return float(auc)

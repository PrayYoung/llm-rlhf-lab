"""
Dataset utilities for preference alignment workflows.

Author: peiyan yang
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Sequence

from datasets import Dataset

from templates.chat_template import ConversationTemplate, Message


def read_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def split_dataset(dataset: Dataset, eval_ratio: float, seed: int) -> tuple[Dataset, Dataset | None]:
    if 0.0 < eval_ratio < 1.0:
        split = dataset.train_test_split(test_size=eval_ratio, seed=seed)
        return split["train"], split["test"]
    return dataset, None


def truncate_text(text: str, max_length: int) -> str:
    if len(text) <= max_length:
        return text
    return text[: max_length - 3] + "..."


def prepare_prompt(messages: Sequence[Message], template: ConversationTemplate) -> str:
    return template.render(messages, add_generation_prompt=True)

"""
Utility helpers for writing evaluation reports.

Author: peiyan yang
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown_report(
    path: Path,
    title: str,
    metrics: Dict[str, float],
    samples: List[Dict[str, object]] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}", ""]
    lines.append("## Metrics")
    for key, value in metrics.items():
        lines.append(f"- **{key}**: {value}")
    if samples:
        lines.append("")
        lines.append("## Samples")
        for sample in samples:
            lines.append(f"- **{sample.get('task', 'sample')}** (score={sample.get('score', 'n/a')}):")
            lines.append(f"  {sample.get('response', '')}")
    path.write_text("\n".join(lines), encoding="utf-8")


def dump_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

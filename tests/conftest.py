"""
Pytest fixtures for llm-rlhf-lab.

Author: peiyan yang
"""
from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture()
def tmp_jsonl(tmp_path: Path):
    def _write(filename: str, rows):
        path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(row + "\n")
        return path

    return _write

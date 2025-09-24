"""
Verify environment prerequisites for llm-rlhf-lab.

Author: peiyan yang
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Dict

import typer
from rich.console import Console

console = Console()
app = typer.Typer(help="Check versions of critical dependencies and GPU availability.")


def _check_module(name: str) -> Dict[str, str]:
    try:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", "unknown")
        return {"name": name, "version": version, "status": "ok"}
    except Exception as exc:
        return {"name": name, "version": "n/a", "status": f"missing ({exc})"}


@app.command()
def main() -> None:
    checks = ["torch", "transformers", "trl", "datasets", "peft", "accelerate"]
    rows = [_check_module(name) for name in checks]

    console.rule("Dependency Summary")
    for row in rows:
        console.print(f"{row['name']:>12}: {row['version']:>12} [{row['status']}]")

    try:
        import torch

        gpu_info = "available" if torch.cuda.is_available() else "not available"
        console.print(f"CUDA: {gpu_info}")
        if torch.cuda.is_available():
            console.print(f"- Device count: {torch.cuda.device_count()}")
            console.print(f"- Current device: {torch.cuda.current_device()}")
            console.print(f"- Device name: {torch.cuda.get_device_name()}")
    except Exception as exc:
        console.print(f"[red]Failed to query CUDA info: {exc}[/red]")

    env_file = Path(".env")
    if env_file.exists():
        console.print(f"Found .env file at {env_file}")
    else:
        console.print("No .env file detected. Use .env.example as a template.")


if __name__ == "__main__":
    app()

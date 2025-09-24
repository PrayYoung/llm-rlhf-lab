"""
Utility script to export checkpoints to local folder or Hugging Face Hub.

Author: peiyan yang
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

console = Console()
app = typer.Typer(help="Export trained checkpoints to a target directory or Hugging Face Hub.")


@app.command()
def main(
    source_dir: Path = typer.Option(..., exists=True, file_okay=False, help="Checkpoint directory to export."),
    target_dir: Optional[Path] = typer.Option(None, help="Local directory where the checkpoint will be copied."),
    push_to_hub: bool = typer.Option(False, help="Whether to push to Hugging Face Hub."),
    repo_id: Optional[str] = typer.Option(None, help="Target Hugging Face repo id (username/model_name)."),
    private: bool = typer.Option(False, help="Push the repository as private."),
) -> None:
    if target_dir:
        target_dir.mkdir(parents=True, exist_ok=True)
        console.log(f"Copying checkpoint to {target_dir}")
        shutil.copytree(source_dir, target_dir / source_dir.name, dirs_exist_ok=True)

    if push_to_hub:
        if repo_id is None:
            console.print("[red]repo_id is required when push_to_hub is True.[/red]")
            raise typer.Exit(code=1)
        console.log(f"Pushing {source_dir} to Hugging Face Hub repo {repo_id}")
        from huggingface_hub import HfApi

        api = HfApi()
        api.upload_folder(
            folder_path=str(source_dir),
            repo_id=repo_id,
            private=private,
        )
    console.log("Export completed.")


if __name__ == "__main__":
    app()

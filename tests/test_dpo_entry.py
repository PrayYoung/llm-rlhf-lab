"""
Smoke tests for the DPO CLI.

Author: peiyan yang
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from dpo.run_dpo import app

runner = CliRunner()


def test_dpo_cli_invokes_trainer(tmp_path: Path):
    config_path = tmp_path / "train.yaml"
    config_path.write_text(
        json.dumps(
            {
                "seed": 1,
                "data": {"path": "data/processed/hhrlhf_dpo.jsonl", "eval_split": 0.0},
                "training": {
                    "output_dir": str(tmp_path / "out"),
                    "per_device_train_batch_size": 1,
                    "gradient_accumulation_steps": 1,
                    "learning_rate": 1e-4,
                    "num_train_epochs": 1,
                    "warmup_ratio": 0.0,
                    "lr_scheduler_type": "linear",
                    "weight_decay": 0.0,
                    "logging_steps": 1,
                    "save_strategy": "no",
                    "save_steps": 1,
                    "max_length": 8,
                    "max_prompt_length": 6,
                    "max_target_length": 2,
                },
                "dpo": {"beta": 0.1, "reference_free": True},
            }
        ),
        encoding="utf-8",
    )
    model_config = tmp_path / "model.yaml"
    model_config.write_text(
        json.dumps({"base_model": "distilgpt2", "tokenizer": {"padding_side": "left"}}),
        encoding="utf-8",
    )
    dataset_path = tmp_path / "data.jsonl"
    dataset_path.write_text(
        json.dumps({"prompt": "User: hi\n\nAssistant:", "chosen": "hello", "rejected": "bye"}) + "\n",
        encoding="utf-8",
    )

    with patch("dpo.run_dpo.load_dataset") as mock_dataset, patch("dpo.run_dpo.AutoTokenizer"), patch(
        "dpo.run_dpo.AutoModelForCausalLM"
    ), patch("dpo.run_dpo.DPOTrainer") as mock_trainer:
        mock_dataset.return_value = {"train": [1]}
        mock_trainer.return_value.train.return_value = {"global_step": 0}
        result = runner.invoke(
            app,
            [
                "--config",
                str(config_path),
                "--model",
                str(model_config),
                "--data",
                str(dataset_path),
            ],
        )
        assert result.exit_code == 0
        assert mock_trainer.called

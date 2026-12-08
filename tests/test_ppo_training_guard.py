"""验证正式 PPO 入口硬拒绝 frozen test/dev。"""

from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.train_ppo_qwen_lora import _preflight, _require_rl_train


@pytest.mark.parametrize(
    "name", ["test_tasks.jsonl", "rl_dev_tasks.jsonl", "train_v2.jsonl"]
)
def test_ppo_training_rejects_non_rl_train(name: str) -> None:
    with pytest.raises(PermissionError, match="rl_train_tasks"):
        _require_rl_train(Path(name))


def _valid_preflight_config() -> dict[str, object]:
    return {
        "model": {
            "base_model_path": "C:/strict-ppo/base",
            "sft_adapter_path": "C:/strict-ppo/best_adapter",
            "use_reference_policy": True,
        },
        "data": {"train_tasks": "C:/strict-ppo/rl_train_tasks.jsonl"},
        "training": {
            "output_dir": "C:/strict-ppo/output",
            "use_reference_policy": True,
            "action_logprob_reduction": "sum",
        },
        "generation": {
            "do_sample": True,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "max_new_tokens": 128,
        },
    }


def test_strict_ppo_preflight_passes_valid_paths_and_math_config(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with (
        patch.object(Path, "is_dir", return_value=True),
        patch.object(Path, "is_file", return_value=True),
        patch.object(Path, "exists", return_value=True),
        patch("scripts.train_ppo_qwen_lora.os.access", return_value=True),
    ):
        report = _preflight(_valid_preflight_config())
        assert report["base_model_path"].endswith("base")
    assert "PPO PREFLIGHT PASS" in capsys.readouterr().out


def test_preflight_rejects_warped_sampling(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with (
        patch.object(Path, "is_dir", return_value=True),
        patch.object(Path, "is_file", return_value=True),
        patch.object(Path, "exists", return_value=True),
        patch("scripts.train_ppo_qwen_lora.os.access", return_value=True),
    ):
        config = _valid_preflight_config()
        config["generation"]["top_p"] = 0.9  # type: ignore[index]
        with pytest.raises(RuntimeError, match="generation.top_p"):
            _preflight(config)
    assert "PPO PREFLIGHT FAILED" in capsys.readouterr().out

"""测试 SFT generator 默认硬拒绝 frozen test。"""

from pathlib import Path

import pytest

from src.training.sft_audit import validate_sft_source_path


PROCESSED = Path("data/benchmarks/scifact/processed")


def test_rl_train_dev_allowed_and_test_rejected() -> None:
    """RL train/dev 可用，test 必须显式 override 才能通过路径守卫。"""

    assert validate_sft_source_path(PROCESSED / "rl_train_tasks.jsonl").name.startswith("rl_train")
    assert validate_sft_source_path(PROCESSED / "rl_dev_tasks.jsonl").name.startswith("rl_dev")
    with pytest.raises(PermissionError):
        validate_sft_source_path(PROCESSED / "test_tasks.jsonl")
    assert validate_sft_source_path(
        PROCESSED / "test_tasks.jsonl", allow_test_override=True
    ).name == "test_tasks.jsonl"


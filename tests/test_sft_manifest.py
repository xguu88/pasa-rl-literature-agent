"""测试 SFT manifest 必含数据、配置和 schema fingerprint。"""

from pathlib import Path

from src.training.sft_manifest import build_sft_manifest


def test_manifest_contains_reproducibility_fingerprints() -> None:
    """使用现有 fixture 文件验证 manifest 字段完整且不声称使用 test。"""

    fixture = Path("tests/fixtures/tasks.jsonl")
    other = Path("tests/fixtures/papers.jsonl")
    manifest = build_sft_manifest(
        train_source=fixture,
        dev_source=fixture,
        train_output=other,
        dev_output=other,
        reward_config=Path("configs/environment.yaml"),
        retrieval_config=Path("configs/retrieval.yaml"),
        num_train_samples=10,
        num_dev_samples=2,
    )
    required = {
        "train_task_source_fingerprint",
        "dev_task_source_fingerprint",
        "prompt_serializer_version",
        "action_schema_version",
        "reward_config_fingerprint",
        "retrieval_config_fingerprint",
        "train_data_sha256",
        "dev_data_sha256",
    }
    assert required <= set(manifest)
    assert not manifest["frozen_test_used"]


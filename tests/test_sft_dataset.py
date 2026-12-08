"""验证 Dataset 字段隔离与超长 assistant 保护。"""

from pathlib import Path

import pytest

from src.training.sft_dataset import SFTDataset
from src.training.sft_tokenization import SFTSequenceTooLongError
from tests.fake_qwen_tokenizer import FakeQwenTokenizer


SAMPLE_PATH = Path(__file__).parent / "fixtures/sft_sample.jsonl"


def test_dataset_returns_only_model_fields_by_default() -> None:
    """metadata 默认不能进入模型 batch。"""

    dataset = SFTDataset(SAMPLE_PATH, FakeQwenTokenizer(), max_seq_length=4096)
    assert set(dataset[0]) == {"input_ids", "attention_mask", "labels"}


def test_dataset_refuses_to_truncate_assistant_target() -> None:
    """max_seq_length 过小时必须失败，不能从尾部裁掉 Action。"""

    dataset = SFTDataset(SAMPLE_PATH, FakeQwenTokenizer(), max_seq_length=10)
    with pytest.raises(SFTSequenceTooLongError):
        _ = dataset[0]

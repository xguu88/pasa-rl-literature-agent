"""验证正式 SFT 入口的安全门禁、硬件策略与报告逻辑。"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.train_sft_qwen_lora import (
    build_parser,
    configure_model_for_sft,
    is_better_checkpoint,
    select_training_dtype,
    serialize_training_report,
    validate_formal_data_paths,
)
from src.training.sft_tokenization import tokenize_sft_example
from tests.fake_qwen_tokenizer import FakeQwenTokenizer, make_sample


def test_formal_cli_defaults() -> None:
    """正式训练默认值必须与已验证的 T4 方案一致。"""

    args = build_parser().parse_args(["--model-path", "/models/Qwen3-1.7B"])
    assert args.max_seq_length == 2304
    assert args.epochs == 3
    assert args.batch_size == 1
    assert args.gradient_accumulation_steps == 8
    assert args.learning_rate == pytest.approx(2e-4)
    assert args.seed == 42


def test_formal_train_rejects_frozen_test_before_file_access() -> None:
    """任何把 frozen test 放入 train/dev 的调用都必须在读取前失败。"""

    with pytest.raises(PermissionError, match="禁止 frozen test"):
        validate_formal_data_paths("test_tasks.jsonl", "dev_v2.jsonl")
    with pytest.raises(PermissionError, match="禁止 frozen test"):
        validate_formal_data_paths("train_v2.jsonl", "test_tasks.jsonl")


def test_formal_assistant_mask_is_nonempty_and_prompt_is_masked() -> None:
    """正式入口复用的 tokenizer 必须只监督完整 assistant span。"""

    encoded = tokenize_sft_example(
        FakeQwenTokenizer(), make_sample(), max_seq_length=2304
    )
    assert all(label == -100 for label in encoded.labels[: encoded.prompt_tokens])
    assert encoded.assistant_tokens > 0
    assert len(encoded.labels) == len(encoded.input_ids)


def test_cuda_dtype_policy_is_always_fp16() -> None:
    """CUDA 不根据 BF16 能力切换；CPU fallback 才用 FP32。"""

    assert select_training_dtype(True) is torch.float16
    assert select_training_dtype(False) is torch.float32


class FakeTrainingModel:
    """记录 gradient checkpointing 与 input grads 配置调用。"""

    def __init__(self) -> None:
        self.config = SimpleNamespace(use_cache=True)
        self.gradient_checkpointing_called = False
        self.input_grads_called = False

    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing_called = True

    def enable_input_require_grads(self) -> None:
        self.input_grads_called = True


def test_gradient_checkpointing_configuration() -> None:
    """模型必须关闭 cache 并启用两类梯度配置。"""

    model = FakeTrainingModel()
    flags = configure_model_for_sft(model)
    assert model.config.use_cache is False
    assert model.gradient_checkpointing_called
    assert model.input_grads_called
    assert all(flags.values())


def test_checkpoint_selection_uses_generation_metric_priority() -> None:
    """validation 优先级必须高于 action type 与 exact match。"""

    best = {
        "action_validation_rate": 0.90,
        "action_type_accuracy": 0.99,
        "exact_target_match_rate": 0.99,
    }
    higher_validation = {
        "action_validation_rate": 0.91,
        "action_type_accuracy": 0.10,
        "exact_target_match_rate": 0.10,
    }
    lower_validation = {
        "action_validation_rate": 0.89,
        "action_type_accuracy": 1.0,
        "exact_target_match_rate": 1.0,
    }
    assert is_better_checkpoint(higher_validation, best)
    assert not is_better_checkpoint(lower_validation, best)


def test_training_report_is_json_serializable() -> None:
    """正式报告不得包含 Path、dtype 等不可 JSON 序列化对象。"""

    report = {
        "model": "/models/Qwen3-1.7B",
        "dtype": "float16",
        "gpu": "Tesla T4",
        "train_samples": 1983,
        "dev_samples": 358,
        "max_seq_length": 2304,
        "optimizer_steps": 2,
        "history": [{"train_loss": 1.0, "action_validation_rate": 0.5}],
        "best_checkpoint": "best_adapter",
        "peak_vram_bytes": 123,
        "seed": 42,
        "frozen_test_read": False,
    }
    decoded = json.loads(serialize_training_report(report))
    assert decoded == report

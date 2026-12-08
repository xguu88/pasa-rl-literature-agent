"""验证 LoRA 注入前的真实模块名发现与参数统计。"""

import torch

from src.training.lora_utils import inspect_lora_target_modules, trainable_parameter_stats


class FakeAttention(torch.nn.Module):
    """模拟 Qwen attention 投影层命名。"""

    def __init__(self) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(2, 2)
        self.k_proj = torch.nn.Linear(2, 2)
        self.v_proj = torch.nn.Linear(2, 2)
        self.o_proj = torch.nn.Linear(2, 2)


class FakeMLP(torch.nn.Module):
    """模拟 Qwen MLP 投影层命名。"""

    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = torch.nn.Linear(2, 2)
        self.up_proj = torch.nn.Linear(2, 2)
        self.down_proj = torch.nn.Linear(2, 2)


class FakeQwen(torch.nn.Module):
    """组合 attention 与 MLP，供默认测试离线使用。"""

    def __init__(self) -> None:
        super().__init__()
        self.attention = FakeAttention()
        self.mlp = FakeMLP()


def test_all_requested_lora_targets_are_discovered() -> None:
    """七类 baseline 目标必须通过实际 named_modules 发现。"""

    model = FakeQwen()
    audit = inspect_lora_target_modules(model)
    assert not audit.missing_targets
    assert len(audit.present_targets) == 7
    assert audit.matched_module_names["q_proj"] == ["attention.q_proj"]


def test_parameter_stats_are_consistent() -> None:
    """可训练参数比例必须由 requires_grad 动态计算。"""

    model = FakeQwen()
    next(model.parameters()).requires_grad = False
    stats = trainable_parameter_stats(model)
    assert 0 < stats["trainable_parameters"] < stats["total_parameters"]
    assert 0.0 < stats["trainable_ratio"] < 1.0

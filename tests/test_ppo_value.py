"""验证 value head 使用最后 prompt token 且可获得梯度。"""

import torch

from src.training.ppo_value import ScalarValueHead


def test_value_head_selects_last_prompt_token_and_backpropagates() -> None:
    head = ScalarValueHead(3)
    hidden = (
        torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3).requires_grad_()
    )
    values = head(hidden, torch.tensor([2, 4]))
    assert values.shape == (2,)
    values.sum().backward()
    assert head.projection.weight.grad is not None
    assert hidden.grad is not None
    assert torch.all(hidden.grad[0, :1] == 0)
    assert torch.any(hidden.grad[0, 1] != 0)


def test_value_head_casts_only_selected_bfloat16_hidden_to_fp32() -> None:
    head = ScalarValueHead(3)
    hidden = torch.arange(15, dtype=torch.bfloat16).reshape(1, 5, 3)
    values = head(hidden, torch.tensor([3]))
    assert values.dtype is torch.float32
    assert values.shape == (1,)

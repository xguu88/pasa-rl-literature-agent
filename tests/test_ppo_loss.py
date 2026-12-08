"""验证 PPO clipping、零 advantage 与有限数门禁。"""

import pytest
import torch

from src.training.ppo_loss import clipped_ppo_loss


def _loss(new: torch.Tensor, advantage: torch.Tensor):
    zeros = torch.zeros_like(new)
    return clipped_ppo_loss(
        new,
        zeros,
        advantage,
        zeros.clone().requires_grad_(),
        zeros,
        zeros,
        torch.ones_like(new),
        clip_range=0.2,
        entropy_coef=0.0,
    )


def test_positive_advantage_clips_large_ratio() -> None:
    output = _loss(torch.log(torch.tensor([2.0])), torch.tensor([1.0]))
    assert output.policy_loss.item() == pytest.approx(-1.2)
    assert output.clip_fraction.item() == 1.0


def test_negative_advantage_uses_unclipped_penalty_for_large_ratio() -> None:
    output = _loss(torch.log(torch.tensor([2.0])), torch.tensor([-1.0]))
    assert output.policy_loss.item() == pytest.approx(2.0)


def test_equal_action_logprobs_produce_ratio_one() -> None:
    output = _loss(torch.tensor([0.0]), torch.tensor([1.0]))
    assert output.log_ratio_mean.item() == pytest.approx(0.0)
    assert output.ratio_mean.item() == pytest.approx(1.0)


def test_macro_action_sum_ratio_is_not_mean_token_ratio() -> None:
    zeros = torch.zeros(1)
    output = clipped_ppo_loss(
        torch.tensor([-2.7]),
        torch.tensor([-3.0]),
        torch.tensor([1.0]),
        zeros,
        zeros,
        zeros,
        zeros,
        clip_range=1.0,
        value_coef=0.0,
        entropy_coef=0.0,
    )
    assert output.ratio_mean.item() == pytest.approx(
        torch.exp(torch.tensor(0.3)).item()
    )
    assert output.ratio_mean.item() != pytest.approx(
        torch.exp(torch.tensor(0.15)).item()
    )


def test_zero_advantage_has_zero_policy_loss() -> None:
    output = _loss(torch.tensor([0.5]), torch.tensor([0.0]))
    assert output.policy_loss.item() == pytest.approx(0.0)


def test_nan_is_rejected() -> None:
    with pytest.raises(ValueError, match="NaN/Inf"):
        _loss(torch.tensor([float("nan")]), torch.tensor([1.0]))


def test_extreme_finite_log_ratio_is_safely_clamped_before_exp() -> None:
    output = _loss(torch.tensor([1_000_000.0]), torch.tensor([1.0]))
    assert torch.isfinite(output.total_loss)
    assert output.ratio_mean.item() == pytest.approx(
        torch.exp(torch.tensor(20.0)).item()
    )

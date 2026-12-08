"""验证 GAE terminal、truncated bootstrap 与人工数值。"""

import torch

from src.training.ppo_advantage import compute_gae, normalize_advantages


def test_two_step_terminal_gae_matches_manual_calculation() -> None:
    rewards = torch.tensor([1.0, 2.0])
    values = torch.tensor([0.5, 0.25])
    advantages, returns = compute_gae(
        rewards, values, torch.tensor([0.0, 1.0]), gamma=0.9, gae_lambda=0.8
    )
    # t1: 2 - .25 = 1.75; t0: 1 + .9*.25 - .5 + .9*.8*1.75 = 1.985
    assert torch.allclose(advantages, torch.tensor([1.985, 1.75]), atol=1e-6)
    assert torch.allclose(returns, torch.tensor([2.485, 2.0]), atol=1e-6)


def test_truncated_episode_uses_bootstrap_value() -> None:
    advantages, _ = compute_gae(
        torch.tensor([1.0]),
        torch.tensor([0.5]),
        torch.tensor([0.0]),
        bootstrap_value=2.0,
        gamma=0.9,
        gae_lambda=1.0,
    )
    assert advantages.item() == pytest.approx(2.3)


def test_zero_variance_advantage_is_stable() -> None:
    assert torch.equal(normalize_advantages(torch.ones(3)), torch.zeros(3))


import pytest

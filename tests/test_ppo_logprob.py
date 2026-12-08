"""验证 strict macro-action SUM logprob、causal shift、mask、padding 与 EOS。"""

import math

import pytest
import torch

from src.training.ppo_logprob import (
    build_response_mask,
    masked_causal_action_stats,
    masked_causal_token_stats,
)


def _set_target_logprob(
    logits: torch.Tensor,
    ids: torch.Tensor,
    batch: int,
    predictor_index: int,
    target_logprob: float,
) -> None:
    """把指定 causal target 行构造成精确、非均匀的有限 log-probabilities。"""

    vocab = logits.shape[-1]
    target = int(ids[batch, predictor_index + 1])
    probability = math.exp(target_logprob)
    other_logprob = math.log((1.0 - probability) / (vocab - 1))
    logits[batch, predictor_index].fill_(other_logprob)
    logits[batch, predictor_index, target] = target_logprob


def test_nonuniform_causal_shift_and_response_sum() -> None:
    ids = torch.tensor([[0, 1, 2, 3]])
    mask = torch.tensor([[0, 0, 1, 1]])
    logits = torch.zeros(1, 4, 4)
    _set_target_logprob(logits, ids, 0, 0, -8.0)  # prompt target，必须排除
    _set_target_logprob(logits, ids, 0, 1, -1.0)
    _set_target_logprob(logits, ids, 0, 2, -2.0)

    stats = masked_causal_action_stats(logits, ids, mask)

    assert stats.action_logprobs.shape == (1,)
    assert stats.action_logprobs.item() == pytest.approx(-3.0, abs=1e-6)
    assert stats.token_counts.item() == 2
    assert stats.shifted_response_mask.tolist() == [[0.0, 1.0, 1.0]]
    assert stats.token_logprobs[0, 1:].tolist() == pytest.approx([-1.0, -2.0])


def test_prompt_and_padding_logits_are_excluded() -> None:
    ids = torch.tensor([[0, 1, 2, 3, 0]])
    mask = torch.tensor([[0, 0, 1, 1, 0]])
    baseline = torch.zeros(1, 5, 4)
    _set_target_logprob(baseline, ids, 0, 1, -1.0)
    _set_target_logprob(baseline, ids, 0, 2, -2.0)
    changed = baseline.clone()
    _set_target_logprob(changed, ids, 0, 0, -12.0)  # prompt
    _set_target_logprob(changed, ids, 0, 3, -15.0)  # padding

    first = masked_causal_action_stats(baseline, ids, mask).action_logprobs
    second = masked_causal_action_stats(changed, ids, mask).action_logprobs

    assert first.item() == pytest.approx(-3.0, abs=1e-6)
    assert torch.allclose(first, second)


def test_variable_response_lengths_use_independent_sums() -> None:
    ids = torch.tensor([[0, 1, 2, 0, 0], [0, 1, 2, 3, 1]])
    mask = torch.tensor([[0, 0, 1, 0, 0], [0, 0, 1, 1, 1]])
    logits = torch.zeros(2, 5, 4)
    _set_target_logprob(logits, ids, 0, 1, -1.0)
    _set_target_logprob(logits, ids, 1, 1, -1.0)
    _set_target_logprob(logits, ids, 1, 2, -2.0)
    _set_target_logprob(logits, ids, 1, 3, -3.0)

    action_logprobs, _, counts = masked_causal_token_stats(logits, ids, mask)

    assert action_logprobs.tolist() == pytest.approx([-1.0, -6.0], abs=1e-6)
    assert counts.tolist() == [1.0, 3.0]
    assert build_response_mask(5, 3) == [0, 0, 0, 1, 1]


def test_eos_token_is_part_of_macro_action_sum() -> None:
    eos_token_id = 3
    ids = torch.tensor([[0, 1, 2, eos_token_id]])
    mask = torch.tensor([[0, 0, 1, 1]])
    logits = torch.zeros(1, 4, 4)
    _set_target_logprob(logits, ids, 0, 1, -0.4)
    _set_target_logprob(logits, ids, 0, 2, -0.7)

    stats = masked_causal_action_stats(logits, ids, mask)

    assert stats.token_counts.item() == 2
    assert stats.token_logprobs[0, 2].item() == pytest.approx(-0.7, abs=1e-6)
    assert stats.action_logprobs.item() == pytest.approx(-1.1, abs=1e-6)


def test_reference_sample_log_ratio_uses_two_sequence_sums() -> None:
    ids = torch.tensor([[0, 1, 2, 3]])
    mask = torch.tensor([[0, 0, 1, 1]])
    policy_logits = torch.zeros(1, 4, 4)
    reference_logits = torch.zeros(1, 4, 4)
    _set_target_logprob(policy_logits, ids, 0, 1, -1.0)
    _set_target_logprob(policy_logits, ids, 0, 2, -2.0)
    _set_target_logprob(reference_logits, ids, 0, 1, -1.2)
    _set_target_logprob(reference_logits, ids, 0, 2, -2.3)

    policy_sum = masked_causal_action_stats(policy_logits, ids, mask).action_logprobs
    reference_sum = masked_causal_action_stats(
        reference_logits, ids, mask
    ).action_logprobs

    assert policy_sum.item() == pytest.approx(-3.0, abs=1e-6)
    assert reference_sum.item() == pytest.approx(-3.5, abs=1e-6)
    assert (policy_sum - reference_sum).item() == pytest.approx(0.5, abs=1e-6)


def test_bfloat16_logits_produce_fp32_action_stats_with_gradient() -> None:
    logits = torch.randn(1, 4, 8, dtype=torch.bfloat16, requires_grad=True)
    ids = torch.tensor([[0, 1, 2, 3]])
    mask = torch.tensor([[0, 0, 1, 1]])

    stats = masked_causal_action_stats(logits, ids, mask)
    stats.action_logprobs.sum().backward()

    assert stats.action_logprobs.dtype is torch.float32
    assert stats.mean_token_entropies.dtype is torch.float32
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_empty_response_is_rejected() -> None:
    with pytest.raises(ValueError, match="response token"):
        masked_causal_action_stats(
            torch.zeros(1, 3, 4),
            torch.ones(1, 3, dtype=torch.long),
            torch.zeros(1, 3),
        )

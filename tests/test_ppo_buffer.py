"""验证 rollout buffer episode 隔离、padding 和 frozen old stats。"""

import torch

from src.agent.actions import ActionType, AgentAction
from src.training.ppo_buffer import PPORolloutBuffer
from src.training.ppo_types import PPOConfig, PPORolloutEpisode, PPORolloutStep


def _step(index: int, length: int, done: bool) -> PPORolloutStep:
    return PPORolloutStep(
        task_id="t",
        step_index=index,
        prompt="p",
        input_ids=list(range(length)),
        response_mask=[0, 0] + [1] * (length - 2),
        prompt_length=2,
        response_text="{}",
        action=AgentAction(ActionType.STOP),
        old_logprob=-1.0,
        reference_logprob=None,
        value=0.0,
        environment_reward=1.0,
        kl_penalty=0.0,
        reference_action_log_ratio=0.0,
        total_ppo_reward=1.0,
        done=done,
        truncated=False,
        valid_action=True,
        state={},
        next_state={},
        observation={},
    )


def test_buffer_pads_without_supervising_padding() -> None:
    config = PPOConfig(
        minibatch_size=2, normalize_advantages=False, use_reference_policy=False
    )
    buffer = PPORolloutBuffer(config, pad_token_id=99)
    buffer.add_episode(PPORolloutEpisode("t", [_step(0, 4, False), _step(1, 6, True)]))
    batch = next(buffer.minibatches(generator=torch.Generator().manual_seed(0)))
    assert batch.input_ids.shape == batch.response_mask.shape == (2, 6)
    assert torch.all(batch.response_mask[batch.attention_mask == 0] == 0)
    assert not batch.old_logprobs.requires_grad
    assert not batch.old_values.requires_grad
    assert not batch.advantages.requires_grad
    assert not batch.returns.requires_grad

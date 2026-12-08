"""验证正式 Qwen PPO adapter 的 deterministic mode、raw sampler 与梯度边界。"""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from src.agent.actions import ActionType, AgentAction
from src.training.ppo_policy import QwenPPOPolicy
from src.training.ppo_trainer import PPOTrainer
from src.training.ppo_types import PPOConfig, PPORolloutEpisode, PPORolloutStep
from src.training.ppo_value import ScalarValueHead
from tests.fake_qwen_tokenizer import FakeQwenTokenizer


class DropoutMacroPolicyModel(nn.Module):
    """含高 dropout、冻结 base 和可训练 adapter 的最小 causal LM。"""

    def __init__(self, hidden_size: int = 6, vocab_size: int = 256) -> None:
        super().__init__()
        self.base_embedding = nn.Embedding(vocab_size, hidden_size)
        self.dropout = nn.Dropout(0.9)
        self.lora_adapter = nn.Linear(hidden_size, hidden_size, bias=False)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.base_embedding.requires_grad_(False)
        self.lm_head.requires_grad_(False)
        self.last_generation_kwargs: dict[str, object] = {}

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_hidden_states: bool,
        use_cache: bool,
    ) -> SimpleNamespace:
        del attention_mask, use_cache
        hidden = self.lora_adapter(self.dropout(self.base_embedding(input_ids)))
        logits = self.lm_head(hidden)
        return SimpleNamespace(
            logits=logits,
            hidden_states=(hidden,) if output_hidden_states else None,
        )

    def generate(
        self, *, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs: object
    ) -> torch.Tensor:
        del attention_mask
        self.last_generation_kwargs = kwargs
        response = torch.tensor(
            [[ord("{"), ord("}"), FakeQwenTokenizer.eos_token_id]],
            dtype=torch.long,
            device=input_ids.device,
        )
        return torch.cat([input_ids, response], dim=1)


def _policy() -> tuple[QwenPPOPolicy, DropoutMacroPolicyModel, DropoutMacroPolicyModel]:
    model = DropoutMacroPolicyModel()
    reference = deepcopy(model)
    policy = QwenPPOPolicy(
        model,
        FakeQwenTokenizer(),
        ScalarValueHead(6),
        reference_model=reference,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
    )
    return policy, model, reference


def test_raw_sampler_and_dropout_free_old_new_logprob_match() -> None:
    policy, model, reference = _policy()
    generation = policy.generate([{"role": "user", "content": "state"}])
    kwargs = model.last_generation_kwargs
    assert kwargs["do_sample"] is True
    assert kwargs["temperature"] == 1.0
    assert kwargs["top_p"] == 1.0
    assert kwargs["top_k"] == 0

    policy.train()
    assert not model.training
    assert not reference.training
    ids = torch.tensor([generation.input_ids])
    mask = torch.tensor([generation.response_mask])
    new_logprob, _, _ = policy.evaluate_actions(
        ids, torch.ones_like(ids), mask, torch.tensor([generation.prompt_length])
    )

    assert new_logprob.item() == pytest.approx(generation.old_logprob, abs=1e-6)


def test_reference_remains_eval_and_frozen_through_update() -> None:
    policy, _, reference = _policy()
    generation = policy.generate([{"role": "user", "content": "state"}])
    step = PPORolloutStep(
        task_id="t",
        step_index=0,
        prompt="state",
        input_ids=generation.input_ids,
        response_mask=generation.response_mask,
        prompt_length=generation.prompt_length,
        response_text=generation.text,
        action=AgentAction(ActionType.STOP),
        old_logprob=generation.old_logprob,
        reference_logprob=generation.reference_logprob,
        value=generation.value,
        environment_reward=1.0,
        kl_penalty=0.0,
        reference_action_log_ratio=0.0,
        total_ppo_reward=1.0,
        done=True,
        truncated=False,
        valid_action=True,
        state={},
        next_state={},
        observation={},
    )
    config = PPOConfig(
        ppo_epochs=1,
        minibatch_size=1,
        normalize_advantages=False,
        entropy_coef=0.0,
    )
    trainer = PPOTrainer(policy, object(), config)  # collector is unused by update()

    assert not reference.training
    trainer.update([PPORolloutEpisode("t", [step])])

    assert not reference.training
    assert all(not parameter.requires_grad for parameter in reference.parameters())
    assert all(parameter.grad is None for parameter in reference.parameters())


def test_value_only_gradient_reaches_fp32_head_and_trainable_adapter() -> None:
    policy, model, reference = _policy()
    generation = policy.generate([{"role": "user", "content": "state"}])
    ids = torch.tensor([generation.input_ids])
    mask = torch.tensor([generation.response_mask])
    _, _, values = policy.evaluate_actions(
        ids, torch.ones_like(ids), mask, torch.tensor([generation.prompt_length])
    )

    policy.zero_grad(set_to_none=True)
    values.square().mean().backward()

    assert values.dtype is torch.float32
    assert policy.value_head.projection.weight.grad is not None
    assert model.lora_adapter.weight.grad is not None
    assert model.base_embedding.weight.grad is None
    assert model.lm_head.weight.grad is None
    assert all(parameter.grad is None for parameter in reference.parameters())

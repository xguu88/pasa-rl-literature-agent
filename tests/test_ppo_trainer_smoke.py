"""验证完整 fake-policy PPO update、参数变化和 frozen reference。"""

import pytest
import torch

from src.evaluation.tasks import RetrievalTask
from src.training.ppo_rollout import PPORolloutCollector
from src.training.ppo_testing import TinyTrainablePPOPolicy
from src.training.ppo_trainer import PPOTrainer
from src.training.ppo_types import PPOConfig


def test_trainer_updates_trainable_parameter_but_not_reference(
    fixture_environment,
) -> None:
    policy = TinyTrainablePPOPolicy(
        [
            '{"action":"KeywordSearch","query":"BM25 lexical keyword document ranking","top_k":10}',
            '{"action":"Stop","candidate_ids":[]}',
        ],
        with_reference=True,
    )
    config = PPOConfig(
        max_steps=2,
        ppo_epochs=2,
        minibatch_size=2,
        learning_rate=0.05,
        use_reference_policy=True,
        entropy_coef=0.0,
    )
    collector = PPORolloutCollector(fixture_environment, policy, config)
    trainer = PPOTrainer(policy, collector, config)
    policy_before = policy.policy_logprob.detach().clone()
    value_before = policy.value_bias.detach().clone()
    reference_before = policy.reference_anchor.detach().clone()
    report = trainer.train_batch(
        [RetrievalTask("t", "BM25 lexical keyword document ranking", ["p-bm25"])]
    )
    assert report["optimizer_steps"] == 2
    assert not torch.equal(
        policy.policy_logprob.detach(), policy_before
    ) or not torch.equal(policy.value_bias.detach(), value_before)
    assert torch.equal(policy.reference_anchor.detach(), reference_before)
    assert policy.reference_anchor.grad is None
    assert report["frozen_test_read"] is False
    assert report["mean_response_tokens"] > 0
    assert report["mean_action_logprob"] == pytest.approx(-1.0)
    assert report["mean_reference_action_logprob"] == pytest.approx(-1.1)
    assert report["reference_sample_log_ratio_mean"] == pytest.approx(0.1)
    assert "ppo_log_ratio_mean" in report and "ppo_ratio_mean" in report

"""验证 PPO rollout 的 parse/invalid/Stop/truncated/KL 与 prompt 隔离。"""

from src.evaluation.tasks import RetrievalTask
from src.training.ppo_rollout import PPORolloutCollector
from src.training.ppo_testing import TinyTrainablePPOPolicy
from src.training.ppo_types import PPOConfig


def test_rollout_collects_stop_and_reference_kl(fixture_environment) -> None:
    policy = TinyTrainablePPOPolicy(
        [
            '{"action":"KeywordSearch","query":"BM25 lexical keyword document ranking","top_k":10}',
            '{"action":"Stop","candidate_ids":[]}',
        ],
        with_reference=True,
    )
    config = PPOConfig(max_steps=3, use_reference_policy=True, kl_coef=0.2)
    episode = PPORolloutCollector(fixture_environment, policy, config).collect(
        RetrievalTask("t", "BM25 lexical keyword document ranking", ["p-bm25"])
    )
    assert len(episode.steps) == 2
    assert episode.steps[-1].done
    assert episode.steps[0].kl_penalty == pytest.approx(0.02)
    assert episode.steps[0].reference_action_log_ratio == pytest.approx(0.1)
    assert "relevant_paper_ids" not in episode.steps[0].prompt
    assert "reward_components" not in episode.steps[-1].prompt


def test_invalid_json_is_recorded_and_can_continue(fixture_environment) -> None:
    policy = TinyTrainablePPOPolicy(
        ["not-json", '{"action":"Stop","candidate_ids":[]}']
    )
    config = PPOConfig(max_steps=2, use_reference_policy=False)
    episode = PPORolloutCollector(fixture_environment, policy, config).collect(
        RetrievalTask("bad", "graph retrieval", ["p-graph"])
    )
    assert not episode.steps[0].valid_action
    assert episode.steps[0].environment_reward < 0
    assert len(episode.steps) == 2


def test_rollout_marks_collector_truncation(fixture_environment) -> None:
    policy = TinyTrainablePPOPolicy(
        ['{"action":"KeywordSearch","query":"graph retrieval","top_k":2}']
    )
    episode = PPORolloutCollector(
        fixture_environment,
        policy,
        PPOConfig(max_steps=1, use_reference_policy=False),
    ).collect(RetrievalTask("short", "graph retrieval", ["p-graph"]))
    assert episode.steps[-1].truncated
    assert not episode.steps[-1].done


import pytest

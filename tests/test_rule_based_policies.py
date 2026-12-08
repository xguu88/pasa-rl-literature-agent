"""测试三种规则策略动作序列和完整 Environment trajectory。"""

import json

import pytest

from src.agent.actions import ActionType
from src.agent.baselines import (
    HybridOnlyPolicy,
    KeywordOnlyPolicy,
    KeywordThenSemanticPolicy,
    SemanticOnlyPolicy,
)
from src.environment.literature_env import LiteratureEnvironment
from src.evaluation.agent_evaluator import evaluate_agent_policy
from src.evaluation.tasks import RetrievalTask


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        (KeywordOnlyPolicy(), [ActionType.KEYWORD_SEARCH, ActionType.STOP]),
        (SemanticOnlyPolicy(), [ActionType.SEMANTIC_SEARCH, ActionType.STOP]),
        (HybridOnlyPolicy(), [ActionType.HYBRID_SEARCH, ActionType.STOP]),
        (
            KeywordThenSemanticPolicy(),
            [ActionType.KEYWORD_SEARCH, ActionType.SEMANTIC_SEARCH, ActionType.STOP],
        ),
    ],
)
def test_policy_action_sequences(policy, expected) -> None:  # type: ignore[no-untyped-def]
    """规则策略必须严格生成声明的有限动作序列。"""

    task = RetrievalTask("t", "query", ["p-bm25"])
    assert [action.action for action in policy.actions(task, 10)] == expected


def test_policy_runs_serializable_trajectory_and_evaluator(
    fixture_environment: LiteratureEnvironment,
    fixture_tasks: list[RetrievalTask],
) -> None:
    """Policy 可完整运行轨迹，Agent evaluator 同时报告 reward 外指标。"""

    result, trajectories = evaluate_agent_policy(
        KeywordThenSemanticPolicy(), fixture_environment, fixture_tasks, top_k=10
    )
    assert result.num_tasks == len(fixture_tasks)
    assert result.mean_steps == 3.0 and result.mean_searches == 2.0
    assert result.invalid_action_rate == 0.0
    assert 0.0 <= result.final_hit_at_k <= 1.0
    json.dumps(trajectories[0].to_dict(), ensure_ascii=False)

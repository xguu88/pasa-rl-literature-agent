"""测试增量奖励、重复惩罚、成功与失败 Stop。"""

import pytest

from src.agent.actions import ActionType, AgentAction
from src.environment.literature_env import LiteratureEnvironment
from src.evaluation.tasks import RetrievalTask


def test_reward_uses_delta_not_repeated_current_recall(
    fixture_environment: LiteratureEnvironment,
) -> None:
    """相同 Search 的第二步不得再次获得 Recall/MRR 或新相关论文收益。"""

    task = RetrievalTask("bm25", "BM25 lexical keyword document ranking", ["p-bm25"])
    fixture_environment.reset(task)
    action = AgentAction(ActionType.KEYWORD_SEARCH, query=task.question, top_k=10)
    _, _, first_reward, _, first_info = fixture_environment.step(action)
    _, _, second_reward, _, second_info = fixture_environment.step(action)
    first = first_info["reward_components"]
    second = second_info["reward_components"]
    assert first["delta_recall"] > 0 and first["new_relevant"] > 0
    assert second["delta_recall"] == pytest.approx(0.0)
    assert second["delta_mrr"] == pytest.approx(0.0)
    assert second["new_relevant"] == pytest.approx(0.0)
    assert second["duplicate_query_penalty"] < 0
    assert second_reward < first_reward


def test_duplicate_read_and_failed_stop_have_no_success_bonus(
    fixture_environment: LiteratureEnvironment,
) -> None:
    """重复阅读产生惩罚；没有相关候选时 Stop 不给成功奖励。"""

    task = RetrievalTask("failed", "unrelated", ["not-in-corpus"])
    fixture_environment.reset(task)
    fixture_environment.step(AgentAction(ActionType.READ_PAPER, paper_id="p-bm25"))
    _, _, _, _, duplicate_info = fixture_environment.step(
        AgentAction(ActionType.READ_PAPER, paper_id="p-bm25")
    )
    assert duplicate_info["reward_components"]["duplicate_read_penalty"] < 0
    _, observation, _, done, info = fixture_environment.step(AgentAction(ActionType.STOP))
    assert done and not info["success"] and observation.message == "failed stop"
    assert info["reward_components"]["success_stop_bonus"] == 0.0


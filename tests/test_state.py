"""测试 AgentState 与 AgentTrajectory 的纯数据序列化。"""

import json

from src.agent.actions import ActionType, AgentAction
from src.agent.state import AgentState
from src.agent.trajectory import AgentTrajectory, TrajectoryStep


def _state(step: int) -> AgentState:
    """构造供测试使用的最小状态。"""

    return AgentState(
        task_id="task-1",
        original_query="original",
        current_query="rewritten",
        step=step,
        max_steps=5,
        remaining_budget=3.5,
        action_history=[AgentAction(ActionType.REWRITE_QUERY, query="rewritten")],
        retrieved_paper_ids=["p1"],
        candidate_paper_ids=["p1"],
        read_paper_ids=["p1"],
        selected_paper_ids=["p1"],
        seen_queries=["original", "rewritten"],
    )


def test_state_is_json_serializable() -> None:
    """状态字典不得包含模型或不可序列化枚举对象。"""

    state = _state(1)
    encoded = json.dumps(state.to_dict(), ensure_ascii=False)
    assert '"action": "RewriteQuery"' in encoded
    assert state.remaining_steps == 4


def test_trajectory_is_json_serializable() -> None:
    """完整轨迹应能直接序列化且允许 reward 暂时为空。"""

    before = _state(0)
    after = _state(1)
    step = TrajectoryStep(
        step=1,
        state_before=before,
        action=AgentAction(ActionType.SEMANTIC_SEARCH, query="query", top_k=10),
        observation={"paper_ids": ["p1"]},
        reward=None,
        state_after=after,
    )
    trajectory = AgentTrajectory(task_id="task-1", steps=[step])
    restored = json.loads(json.dumps(trajectory.to_dict(), ensure_ascii=False))
    assert restored["steps"][0]["reward"] is None
    assert restored["steps"][0]["state_after"]["step"] == 1


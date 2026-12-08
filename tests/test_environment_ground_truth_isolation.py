"""测试 ground truth 不进入 Agent 可见状态、观察或 prompt 数据。"""

import json

from src.agent.actions import ActionType, AgentAction
from src.environment.literature_env import LiteratureEnvironment
from src.evaluation.tasks import RetrievalTask


def test_truth_is_private_and_trajectory_is_serializable(
    fixture_environment: LiteratureEnvironment,
) -> None:
    """隐藏标签不出现在 reset/Rewrite 轨迹中，但 reward 轨迹仍可 JSON 序列化。"""

    secret = "ground-truth-secret-paper"
    task = RetrievalTask("private", "visible query", [secret])
    state, observation = fixture_environment.reset(task)
    fixture_environment.step(AgentAction(ActionType.REWRITE_QUERY, query="rewritten query"))
    assert fixture_environment.trajectory is not None
    visible = {
        "state": state.to_dict(),
        "observation": observation.to_dict(),
        "trajectory": fixture_environment.trajectory.to_dict(),
    }
    encoded = json.dumps(visible, ensure_ascii=False)
    assert secret not in encoded
    assert "relevant_paper_ids" not in encoded
    assert json.loads(encoded)["trajectory"]["steps"][0]["reward_components"]


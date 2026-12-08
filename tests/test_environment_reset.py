"""测试 LiteratureEnvironment reset 和纯数据初始观察。"""

import json

from src.environment.literature_env import LiteratureEnvironment
from src.evaluation.tasks import RetrievalTask


def test_reset_initializes_visible_memory_without_truth(
    fixture_environment: LiteratureEnvironment,
) -> None:
    """reset 只暴露 query 和空记忆，不序列化 relevant_paper_ids。"""

    task = RetrievalTask("secret-task", "visible question", ["secret-label-id"])
    state, observation = fixture_environment.reset(task)
    assert state.task_id == task.task_id
    assert state.current_query == task.question
    assert state.seen_queries == [task.question]
    assert state.candidate_paper_ids == []
    encoded = json.dumps(
        {"state": state.to_dict(), "observation": observation.to_dict()},
        ensure_ascii=False,
    )
    assert "secret-label-id" not in encoded
    assert observation.remaining_budget["steps"] == state.max_steps


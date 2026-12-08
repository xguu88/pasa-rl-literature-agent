"""使用成功率和检索质量共同评价完整 Agent trajectory。"""

from dataclasses import asdict, dataclass
from typing import Any

from src.agent.baselines import RuleBasedPolicy
from src.agent.trajectory import AgentTrajectory
from src.environment.literature_env import LiteratureEnvironment
from src.evaluation.metrics import hit_at_k, recall_at_k
from src.evaluation.tasks import RetrievalTask


@dataclass(slots=True)
class AgentEvaluationResult:
    """保存轨迹成功、最终检索质量、成本和无效动作统计。"""

    policy: str
    num_tasks: int
    top_k: int
    success_rate: float
    final_hit_at_k: float
    final_recall_at_k: float
    mean_steps: float
    mean_searches: float
    mean_reads: float
    mean_reward: float
    invalid_action_rate: float

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 兼容字典。"""

        return asdict(self)


def evaluate_agent_policy(
    policy: RuleBasedPolicy,
    environment: LiteratureEnvironment,
    tasks: list[RetrievalTask],
    *,
    top_k: int = 20,
) -> tuple[AgentEvaluationResult, list[AgentTrajectory]]:
    """逐任务运行完整轨迹，指标真值只在 evaluator 内部使用。"""

    if not tasks:
        raise ValueError("tasks 不能为空")
    totals = {
        "success": 0.0,
        "hit": 0.0,
        "recall": 0.0,
        "steps": 0.0,
        "searches": 0.0,
        "reads": 0.0,
        "reward": 0.0,
        "invalid": 0.0,
        "actions": 0.0,
    }
    trajectories: list[AgentTrajectory] = []
    for task in tasks:
        trajectory = policy.run(environment, task, top_k=top_k)
        trajectories.append(trajectory)
        if not trajectory.steps:
            raise RuntimeError(f"空 trajectory: task_id={task.task_id}")
        final_state = trajectory.steps[-1].state_after
        retrieved = final_state.candidate_paper_ids
        relevant = set(task.relevant_paper_ids)
        totals["success"] += float(bool(trajectory.success))
        totals["hit"] += hit_at_k(retrieved, relevant, top_k)
        totals["recall"] += recall_at_k(retrieved, relevant, top_k)
        totals["steps"] += len(trajectory.steps)
        totals["searches"] += final_state.search_count
        totals["reads"] += final_state.read_count
        totals["reward"] += float(trajectory.total_reward or 0.0)
        totals["actions"] += len(trajectory.steps)
        totals["invalid"] += sum(
            not bool(step.observation.get("valid_action", True)) for step in trajectory.steps
        )
    count = len(tasks)
    result = AgentEvaluationResult(
        policy=policy.name,
        num_tasks=count,
        top_k=top_k,
        success_rate=totals["success"] / count,
        final_hit_at_k=totals["hit"] / count,
        final_recall_at_k=totals["recall"] / count,
        mean_steps=totals["steps"] / count,
        mean_searches=totals["searches"] / count,
        mean_reads=totals["reads"] / count,
        mean_reward=totals["reward"] / count,
        invalid_action_rate=(totals["invalid"] / totals["actions"] if totals["actions"] else 0.0),
    )
    return result, trajectories


"""定义文献检索环境预算、检索深度和可解释奖励参数。"""

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class EnvironmentConfig:
    """集中保存环境预算和动作奖励，便于训练与推理解耦。"""

    max_steps: int = 6
    max_searches: int = 3
    max_reads: int = 3
    search_top_k: int = 20
    stop_success_k: int = 10
    action_costs: dict[str, float] = field(
        default_factory=lambda: {
            "RewriteQuery": -0.02,
            "KeywordSearch": -0.05,
            "SemanticSearch": -0.08,
            "HybridSearch": -0.10,
            "Rerank": -0.06,
            "ExpandCitation": -0.05,
            "ReadPaper": -0.03,
            "Stop": 0.0,
        }
    )
    delta_recall_weight: float = 2.0
    delta_mrr_weight: float = 1.0
    new_relevant_reward: float = 0.25
    first_hit_bonus: float = 0.5
    success_stop_bonus: float = 1.0
    step_cost: float = -0.01
    duplicate_query_penalty: float = -0.10
    duplicate_read_penalty: float = -0.10
    invalid_action_penalty: float = -0.50
    budget_penalty: float = -1.0

    def validate(self) -> None:
        """验证所有预算和检索深度都是正整数。"""

        for name in ("max_steps", "max_searches", "max_reads", "search_top_k", "stop_success_k"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} 必须是大于 0 的整数")

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "EnvironmentConfig":
        """从 YAML environment/action_costs/reward 配置构造对象。"""

        environment = data.get("environment", {})
        reward = data.get("reward", {})
        defaults = cls()
        config = cls(
            max_steps=environment.get("max_steps", 6),
            max_searches=environment.get("max_searches", 3),
            max_reads=environment.get("max_reads", environment.get("max_papers_read", 3)),
            search_top_k=environment.get("search_top_k", 20),
            stop_success_k=environment.get("stop_success_k", 10),
            action_costs=dict(data.get("action_costs", defaults.action_costs)),
            delta_recall_weight=reward.get("delta_recall_weight", 2.0),
            delta_mrr_weight=reward.get("delta_mrr_weight", 1.0),
            new_relevant_reward=reward.get("new_relevant_reward", 0.25),
            first_hit_bonus=reward.get("first_hit_bonus", 0.5),
            success_stop_bonus=reward.get("success_stop_bonus", 1.0),
            step_cost=reward.get("step_cost", -0.01),
            duplicate_query_penalty=reward.get("duplicate_query_penalty", -0.10),
            duplicate_read_penalty=reward.get("duplicate_read_penalty", -0.10),
            invalid_action_penalty=reward.get("invalid_action_penalty", -0.50),
            budget_penalty=reward.get("budget_penalty", -1.0),
        )
        config.validate()
        return config

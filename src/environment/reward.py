"""定义增量、可解释且可直接序列化的环境奖励分量。"""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(slots=True)
class RewardComponents:
    """每个字段都是本步实际奖励贡献，total 为所有分量之和。"""

    delta_recall: float = 0.0
    delta_mrr: float = 0.0
    new_relevant: float = 0.0
    first_hit_bonus: float = 0.0
    success_stop_bonus: float = 0.0
    step_cost: float = 0.0
    keyword_search_cost: float = 0.0
    semantic_search_cost: float = 0.0
    hybrid_search_cost: float = 0.0
    rewrite_cost: float = 0.0
    rerank_cost: float = 0.0
    expand_citation_cost: float = 0.0
    read_cost: float = 0.0
    stop_cost: float = 0.0
    duplicate_query_penalty: float = 0.0
    duplicate_read_penalty: float = 0.0
    invalid_action_penalty: float = 0.0
    budget_penalty: float = 0.0
    total: float = 0.0

    def finalize(self) -> "RewardComponents":
        """汇总除 total 外全部字段并返回自身。"""

        values = asdict(self)
        values.pop("total")
        self.total = float(sum(values.values()))
        return self

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 兼容字典。"""

        return asdict(self)

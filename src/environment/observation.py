"""定义 Agent 可见、纯数据且不含 ground truth 的环境观察。"""

from dataclasses import asdict, dataclass, field
from typing import Any

from src.agent.actions import ActionType
from src.retrieval.types import RetrievalResult


@dataclass(slots=True)
class EnvironmentObservation:
    """保存一次动作的可见结果，不持有 Retriever 或 benchmark 标签。"""

    action_type: ActionType | None
    query_used: str | None = None
    retrieved_results: list[RetrievalResult] = field(default_factory=list)
    new_paper_ids: list[str] = field(default_factory=list)
    read_paper: dict[str, Any] | None = None
    message: str = ""
    remaining_budget: dict[str, int] = field(default_factory=dict)
    terminated: bool = False
    valid_action: bool = True
    events: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """转换为可直接 JSON 序列化且不含对象引用的字典。"""

        data = asdict(self)
        data["action_type"] = self.action_type.value if self.action_type is not None else None
        data["retrieved_results"] = [item.to_dict() for item in self.retrieved_results]
        return data

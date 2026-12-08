"""聚合 Retriever 在离线任务集上的检索指标。"""

from dataclasses import asdict, dataclass
from typing import Any, Sequence

from src.evaluation.metrics import hit_at_k, mrr, ndcg_at_k, ndcg_at_k_graded, recall_at_k
from src.evaluation.tasks import RetrievalTask
from src.retrieval.base import Retriever


@dataclass(slots=True)
class RetrievalEvaluationResult:
    """保存基线评估所需的固定指标及平均返回数量。"""

    num_tasks: int
    hit_at_1: float
    hit_at_5: float
    hit_at_10: float
    recall_at_5: float
    recall_at_10: float
    recall_at_20: float
    mrr: float
    ndcg_at_10: float
    average_num_results: float

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 报告字典。"""

        return asdict(self)


def evaluate_retriever(
    retriever: Retriever,
    tasks: Sequence[RetrievalTask],
    top_k: int,
) -> RetrievalEvaluationResult:
    """对每个任务检索 top_k 条，并对固定指标做宏平均。"""

    if not isinstance(retriever, Retriever):
        raise TypeError("retriever 必须实现 Retriever 接口")
    if not tasks:
        raise ValueError("tasks 不能为空")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k 必须是大于 0 的整数")

    totals = {
        "hit_at_1": 0.0,
        "hit_at_5": 0.0,
        "hit_at_10": 0.0,
        "recall_at_5": 0.0,
        "recall_at_10": 0.0,
        "recall_at_20": 0.0,
        "mrr": 0.0,
        "ndcg_at_10": 0.0,
        "num_results": 0.0,
    }
    for task in tasks:
        relevant = set(task.relevant_paper_ids)
        results = retriever.retrieve(task.question, top_k=top_k)
        retrieved = [result.paper_id for result in results]
        totals["hit_at_1"] += hit_at_k(retrieved, relevant, 1)
        totals["hit_at_5"] += hit_at_k(retrieved, relevant, 5)
        totals["hit_at_10"] += hit_at_k(retrieved, relevant, 10)
        totals["recall_at_5"] += recall_at_k(retrieved, relevant, 5)
        totals["recall_at_10"] += recall_at_k(retrieved, relevant, 10)
        totals["recall_at_20"] += recall_at_k(retrieved, relevant, 20)
        totals["mrr"] += mrr(retrieved, relevant)
        totals["ndcg_at_10"] += (
            ndcg_at_k_graded(retrieved, task.relevance_grades, 10)
            if task.relevance_grades is not None
            else ndcg_at_k(retrieved, relevant, 10)
        )
        totals["num_results"] += len(results)

    count = len(tasks)
    return RetrievalEvaluationResult(
        num_tasks=count,
        hit_at_1=totals["hit_at_1"] / count,
        hit_at_5=totals["hit_at_5"] / count,
        hit_at_10=totals["hit_at_10"] / count,
        recall_at_5=totals["recall_at_5"] / count,
        recall_at_10=totals["recall_at_10"] / count,
        recall_at_20=totals["recall_at_20"] / count,
        mrr=totals["mrr"] / count,
        ndcg_at_10=totals["ndcg_at_10"] / count,
        average_num_results=totals["num_results"] / count,
    )

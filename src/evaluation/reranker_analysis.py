"""计算进入重排器前的候选召回率与纯排序 Oracle 理论上界。"""

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from src.evaluation.metrics import hit_at_k, mrr, ndcg_at_k, ndcg_at_k_graded, recall_at_k
from src.evaluation.tasks import RetrievalTask


@dataclass(slots=True)
class CandidatePoolMetrics:
    """保存指定候选深度的召回覆盖与理想重排指标。"""

    candidate_top_n: int
    candidate_hit_rate: float
    candidate_recall: float
    oracle_hit_at_1: float
    oracle_mrr: float
    oracle_ndcg_at_10: float

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 兼容字典。"""

        return asdict(self)


def _oracle_ranking(candidate_ids: list[str], task: RetrievalTask) -> list[str]:
    """仅在候选池内将相关论文按 relevance grade 降序放到最前。"""

    grades = task.relevance_grades or {
        paper_id: 1.0 for paper_id in task.relevant_paper_ids
    }
    indexed = list(enumerate(candidate_ids))
    indexed.sort(
        key=lambda item: (
            -float(grades.get(item[1], 0.0) > 0),
            -float(grades.get(item[1], 0.0)),
            item[0],
        )
    )
    return [paper_id for _, paper_id in indexed]


def evaluate_candidate_pool(
    tasks: Sequence[RetrievalTask],
    rankings: Mapping[str, Sequence[str]],
    candidate_top_n: int,
) -> CandidatePoolMetrics:
    """对现有候选排名计算宏平均 Candidate Recall 与 Oracle 指标。"""

    if not tasks:
        raise ValueError("tasks 不能为空")
    if isinstance(candidate_top_n, bool) or not isinstance(candidate_top_n, int) or candidate_top_n <= 0:
        raise ValueError("candidate_top_n 必须是大于 0 的整数")
    totals = {
        "hit": 0.0,
        "recall": 0.0,
        "oracle_hit": 0.0,
        "oracle_mrr": 0.0,
        "oracle_ndcg": 0.0,
    }
    for task in tasks:
        if task.task_id not in rankings:
            raise KeyError(f"缺少任务候选排名: {task.task_id}")
        candidate_ids = list(rankings[task.task_id])[:candidate_top_n]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError(f"候选排名包含重复 paper_id: task_id={task.task_id}")
        relevant = set(task.relevant_paper_ids)
        oracle = _oracle_ranking(candidate_ids, task)
        totals["hit"] += hit_at_k(candidate_ids, relevant, candidate_top_n)
        totals["recall"] += recall_at_k(candidate_ids, relevant, candidate_top_n)
        totals["oracle_hit"] += hit_at_k(oracle, relevant, 1)
        totals["oracle_mrr"] += mrr(oracle, relevant)
        totals["oracle_ndcg"] += (
            ndcg_at_k_graded(oracle, task.relevance_grades, 10)
            if task.relevance_grades is not None
            else ndcg_at_k(oracle, relevant, 10)
        )
    count = len(tasks)
    return CandidatePoolMetrics(
        candidate_top_n=candidate_top_n,
        candidate_hit_rate=totals["hit"] / count,
        candidate_recall=totals["recall"] / count,
        oracle_hit_at_1=totals["oracle_hit"] / count,
        oracle_mrr=totals["oracle_mrr"] / count,
        oracle_ndcg_at_10=totals["oracle_ndcg"] / count,
    )


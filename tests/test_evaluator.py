"""测试任务加载与 Retriever 聚合指标，不依赖 BM25 第三方包。"""

from pathlib import Path

import pytest

from src.evaluation.evaluator import evaluate_retriever
from src.evaluation.tasks import RetrievalTask, TaskValidationError, load_tasks_jsonl
from src.retrieval.base import Retriever
from src.retrieval.types import RetrievalResult, RetrievalSource


FIXTURES = Path(__file__).parent / "fixtures"


class FixedRetriever(Retriever):
    """按问题返回固定 ID 列表的确定性测试 Retriever。"""

    def __init__(self, rankings: dict[str, list[str]]) -> None:
        self.rankings = rankings

    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievalResult]:
        """把预设 ID 转成符合统一接口的轻量结果。"""

        return [
            RetrievalResult(
                paper_id=paper_id,
                title=paper_id,
                score=float(len(ids) - index),
                rank=index + 1,
                source=RetrievalSource.BM25,
            )
            for ids in [self.rankings[query][:top_k]]
            for index, paper_id in enumerate(ids)
        ]


def test_task_fixture_loads() -> None:
    """人工任务 fixture 必须严格加载且真值非空。"""

    tasks = load_tasks_jsonl(FIXTURES / "tasks.jsonl")
    assert len(tasks) == 6
    assert all(task.relevant_paper_ids for task in tasks)


def test_task_loader_rejects_empty_relevant_ids() -> None:
    """空 relevant_paper_ids 应在 loader 阶段拒绝。"""

    with pytest.raises(TaskValidationError, match="line 1"):
        load_tasks_jsonl(FIXTURES / "invalid_tasks.jsonl")


def test_evaluator_aggregates_macro_metrics() -> None:
    """Evaluator 应对任务指标和返回数量取宏平均。"""

    tasks = [
        RetrievalTask("t1", "q1", ["r1"]),
        RetrievalTask("t2", "q2", ["r2"]),
    ]
    retriever = FixedRetriever({"q1": ["r1", "x"], "q2": ["x", "r2"]})
    result = evaluate_retriever(retriever, tasks, top_k=2)
    assert result.num_tasks == 2
    assert result.hit_at_1 == 0.5
    assert result.hit_at_5 == 1.0
    assert result.recall_at_20 == 1.0
    assert result.mrr == 0.75
    assert result.average_num_results == 2.0

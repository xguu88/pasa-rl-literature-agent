"""测试 Candidate Recall 和仅限候选池内的 Oracle 上界。"""

import pytest

from src.evaluation.reranker_analysis import evaluate_candidate_pool
from src.evaluation.tasks import RetrievalTask


def test_candidate_recall_and_oracle_metrics() -> None:
    """候选深度增加可提高召回，Oracle 不能补回候选池外论文。"""

    tasks = [
        RetrievalTask("q1", "one", ["r1", "r2"]),
        RetrievalTask("q2", "two", ["r3"]),
    ]
    rankings = {
        "q1": ["x", "r1", "r2"],
        "q2": ["y", "z", "r3"],
    }
    top_2 = evaluate_candidate_pool(tasks, rankings, 2)
    top_3 = evaluate_candidate_pool(tasks, rankings, 3)
    assert top_2.candidate_hit_rate == pytest.approx(0.5)
    assert top_2.candidate_recall == pytest.approx(0.25)
    assert top_2.oracle_hit_at_1 == pytest.approx(0.5)
    assert top_3.candidate_hit_rate == 1.0
    assert top_3.candidate_recall == 1.0
    assert top_3.oracle_hit_at_1 == 1.0
    assert top_3.oracle_mrr == 1.0


def test_graded_oracle_orders_higher_grade_first() -> None:
    """graded relevance 下 Oracle 应按等级降序取得理想 NDCG。"""

    task = RetrievalTask(
        "q",
        "graded",
        ["low", "high"],
        relevance_grades={"low": 1.0, "high": 3.0},
    )
    metrics = evaluate_candidate_pool([task], {"q": ["x", "low", "high"]}, 3)
    assert metrics.oracle_ndcg_at_10 == pytest.approx(1.0)


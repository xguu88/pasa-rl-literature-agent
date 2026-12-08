"""测试 Hit、Recall、MRR、NDCG 的数学定义与无命中行为。"""

import math

import pytest

from src.evaluation.metrics import hit_at_k, mrr, ndcg_at_k, recall_at_k


def test_hit_and_recall_at_k() -> None:
    """Hit 是二值指标，Recall 按不同相关论文命中数计算。"""

    retrieved = ["x", "r1", "r2"]
    relevant = {"r1", "r2", "r3"}
    assert hit_at_k(retrieved, relevant, 1) == 0.0
    assert hit_at_k(retrieved, relevant, 2) == 1.0
    assert recall_at_k(retrieved, relevant, 2) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)


def test_mrr_uses_first_relevant_rank() -> None:
    """MRR 只取第一个相关结果的倒数排名。"""

    assert mrr(["x", "r1", "r2"], {"r1", "r2"}) == 0.5
    assert mrr(["x", "y"], {"r1"}) == 0.0


def test_ndcg_binary_relevance() -> None:
    """NDCG 使用 binary gain 和 log2 排名折损。"""

    actual_dcg = 1.0 + 1.0 / math.log2(4)
    ideal_dcg = 1.0 + 1.0 / math.log2(3)
    assert ndcg_at_k(["r1", "x", "r2"], {"r1", "r2"}, 3) == pytest.approx(
        actual_dcg / ideal_dcg
    )
    assert ndcg_at_k(["x"], {"r1"}, 10) == 0.0


def test_empty_relevance_is_safe_for_metric_functions() -> None:
    """Loader 会拒绝空真值，指标函数本身仍安全返回零。"""

    assert hit_at_k(["x"], set(), 1) == 0.0
    assert recall_at_k(["x"], set(), 1) == 0.0
    assert mrr(["x"], set()) == 0.0
    assert ndcg_at_k(["x"], set(), 1) == 0.0


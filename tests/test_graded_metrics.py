"""测试 gain=2^rel-1 的 graded NDCG，并保护原 binary NDCG 行为。"""

import math

import pytest

from src.evaluation.metrics import ndcg_at_k, ndcg_at_k_graded


def test_graded_ndcg_perfect_ranking() -> None:
    """按 relevance 3、2、1 排列时 NDCG 应为 1。"""

    relevance = {"a": 3.0, "b": 2.0, "c": 1.0}
    assert ndcg_at_k_graded(["a", "b", "c"], relevance, 3) == pytest.approx(1.0)


def test_graded_ndcg_uses_exponential_gain() -> None:
    """交换 grade 3 与 grade 1 时应符合标准指数 gain 与 log discount。"""

    relevance = {"a": 3.0, "b": 1.0}
    actual = (1.0 / math.log2(2)) + (7.0 / math.log2(3))
    ideal = (7.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert ndcg_at_k_graded(["b", "a"], relevance, 2) == pytest.approx(actual / ideal)


def test_binary_ndcg_behavior_is_unchanged() -> None:
    """原 binary relevance 指标继续使用每个相关文档 gain=1。"""

    assert ndcg_at_k(["r1", "x", "r2"], {"r1", "r2"}, 3) == pytest.approx(
        (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    )


"""测试 RRF 公式、去重、来源 rank 元数据和确定性排序。"""

import pytest

from src.retrieval.rrf import RRFValidationError, reciprocal_rank_fusion
from src.retrieval.types import RetrievalResult, RetrievalSource


def _result(paper_id: str, rank: int, score: float, source: RetrievalSource) -> RetrievalResult:
    """构造最小排名结果。"""

    return RetrievalResult(paper_id, paper_id, score, rank, source)


def test_rrf_formula_and_metadata() -> None:
    """同一论文 rank 3 与 rank 5 的分数应严格符合公式。"""

    fused = reciprocal_rank_fusion(
        {
            "bm25": [_result("paper-a", 3, 2.0, RetrievalSource.BM25)],
            "dense": [_result("paper-a", 5, 0.8, RetrievalSource.DENSE)],
        },
        k=60,
    )
    expected = 1 / 63 + 1 / 65
    assert fused[0].score == pytest.approx(expected)
    assert fused[0].metadata["bm25_rank"] == 3
    assert fused[0].metadata["dense_rank"] == 5
    assert fused[0].metadata["rrf_score"] == pytest.approx(expected)


def test_rrf_rejects_duplicate_within_one_ranking() -> None:
    """同一 Retriever 内重复 paper_id 必须明确拒绝。"""

    duplicate = [
        _result("p", 1, 1.0, RetrievalSource.BM25),
        _result("p", 2, 0.5, RetrievalSource.BM25),
    ]
    with pytest.raises(RRFValidationError, match="重复"):
        reciprocal_rank_fusion({"bm25": duplicate})


def test_rrf_tie_is_stable_and_top_k_applies() -> None:
    """相同融合分数按首次出现稳定排序，并应用 top_k。"""

    results = reciprocal_rank_fusion(
        {
            "bm25": [
                _result("first", 1, 1.0, RetrievalSource.BM25),
                _result("second", 1, 1.0, RetrievalSource.BM25),
            ]
        },
        top_k=1,
    )
    assert [result.paper_id for result in results] == ["first"]


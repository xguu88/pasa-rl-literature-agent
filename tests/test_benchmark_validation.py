"""测试 benchmark 跨文件引用、重复 ID、空 query 与重复 qrel 校验。"""

import pytest

from src.benchmarks.types import BenchmarkQrel, ExternalDocument, ExternalQuery
from src.benchmarks.validation import BenchmarkValidationError, validate_benchmark
from src.evaluation.error_analysis import analyze_retrieval_errors
from src.evaluation.tasks import RetrievalTask


def _valid() -> tuple[list[ExternalDocument], list[ExternalQuery], list[BenchmarkQrel]]:
    """构造最小合法 benchmark 记录。"""

    return (
        [ExternalDocument("d1", "", "text")],
        [ExternalQuery("q1", "query")],
        [BenchmarkQrel("q1", "d1", 1.0)],
    )


@pytest.mark.parametrize(
    "documents,queries,qrels,match",
    [
        (
            [ExternalDocument("d1", "a", ""), ExternalDocument("d1", "b", "")],
            [ExternalQuery("q1", "q")],
            [BenchmarkQrel("q1", "d1", 1.0)],
            "duplicate corpus",
        ),
        (
            [ExternalDocument("d1", "a", "")],
            [ExternalQuery("q1", "q"), ExternalQuery("q1", "q2")],
            [BenchmarkQrel("q1", "d1", 1.0)],
            "duplicate query",
        ),
        (
            [ExternalDocument("d1", "a", "")],
            [ExternalQuery("q1", "q")],
            [BenchmarkQrel("missing", "d1", 1.0)],
            "missing query",
        ),
        (
            [ExternalDocument("d1", "a", "")],
            [ExternalQuery("q1", "q")],
            [BenchmarkQrel("q1", "missing", 1.0)],
            "missing corpus",
        ),
        (
            [ExternalDocument("d1", "a", "")],
            [ExternalQuery("q1", "")],
            [BenchmarkQrel("q1", "d1", 1.0)],
            "query text",
        ),
    ],
)
def test_validation_reports_cross_file_errors(
    documents: list[ExternalDocument],
    queries: list[ExternalQuery],
    qrels: list[BenchmarkQrel],
    match: str,
) -> None:
    """典型非法 benchmark 必须给出可定位原因。"""

    with pytest.raises(BenchmarkValidationError, match=match):
        validate_benchmark(documents, queries, qrels)


def test_duplicate_qrel_and_no_positive_relevance_are_rejected() -> None:
    """重复 pair 和没有正相关文档的 query 不得静默处理。"""

    documents, queries, _ = _valid()
    qrels = [BenchmarkQrel("q1", "d1", 0.0), BenchmarkQrel("q1", "d1", 0.0)]
    with pytest.raises(BenchmarkValidationError) as captured:
        validate_benchmark(documents, queries, qrels)
    assert "duplicate qrel" in str(captured.value)
    assert "no relevant document" in str(captured.value)


def test_error_analysis_uses_only_observed_cases() -> None:
    """Error analysis 应统计真实 case，不伪造不存在的分类。"""

    tasks = [RetrievalTask("q1", "query", ["r"])]
    analysis = analyze_retrieval_errors(
        tasks,
        {
            "bm25": {"q1": ["x"]},
            "dense": {"q1": ["r"]},
            "hybrid": {"q1": ["r"]},
        },
    )
    assert analysis["counts"]["dense_only_hit"] == 1
    assert analysis["counts"]["bm25_only_hit"] == 0


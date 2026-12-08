"""测试 rank_bm25 可用时的离线排序、来源字段和 top_k 限制。"""

import importlib.util
import builtins
from pathlib import Path
import sys
from types import ModuleType

import pytest

from src.retrieval.bm25_retriever import BM25DependencyError, BM25Retriever
from src.retrieval.corpus import PaperCorpus
from src.retrieval.types import RetrievalSource


FIXTURES = Path(__file__).parent / "fixtures"


class FakeBM25Okapi:
    """仅用于验证适配层排序契约的词频测试桩，不替代真实 BM25。"""

    def __init__(self, corpus: list[list[str]], k1: float, b: float) -> None:
        self.corpus = corpus

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        """以 query token 出现次数产生确定性测试分数。"""

        return [
            float(sum(document.count(token) for token in query_tokens))
            for document in self.corpus
        ]


def test_missing_dependency_has_explicit_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """显式模拟缺少 rank_bm25，验证错误分支而不依赖环境条件 skip。"""

    original_import = builtins.__import__

    def blocked_import(name: str, *args: object, **kwargs: object) -> object:
        """只阻断 rank_bm25，其余 import 保持原行为。"""

        if name == "rank_bm25":
            raise ImportError("simulated missing dependency")
        return original_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "rank_bm25", raising=False)
    monkeypatch.setattr(builtins, "__import__", blocked_import)
    corpus = PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl")
    with pytest.raises(BM25DependencyError, match="rank_bm25"):
        BM25Retriever(corpus)


def test_bm25_adapter_ranks_sets_source_and_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """用测试桩覆盖适配层 Top-K、rank 和 source，不宣称验证 BM25 算法。"""

    fake_module = ModuleType("rank_bm25")
    fake_module.BM25Okapi = FakeBM25Okapi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rank_bm25", fake_module)
    corpus = PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl")
    retriever = BM25Retriever(corpus)
    results = retriever.retrieve("BM25 lexical keyword document ranking", top_k=3)
    assert len(results) == 3
    assert results[0].paper_id == "p-bm25"
    assert [result.rank for result in results] == [1, 2, 3]
    assert all(result.source is RetrievalSource.BM25 for result in results)


@pytest.mark.skipif(
    importlib.util.find_spec("rank_bm25") is None,
    reason="当前环境未安装 rank_bm25，按要求不自动安装",
)
def test_bm25_top_result_source_and_limit() -> None:
    """明显 BM25 查询应把对应论文排首位并遵守 top_k。"""

    corpus = PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl")
    retriever = BM25Retriever(corpus)
    results = retriever.retrieve("BM25 lexical keyword document ranking", top_k=3)
    assert len(results) == 3
    assert results[0].paper_id == "p-bm25"
    assert results[0].rank == 1
    assert all(result.source is RetrievalSource.BM25 for result in results)

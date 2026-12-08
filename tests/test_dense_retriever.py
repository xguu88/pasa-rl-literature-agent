"""测试 DenseRetriever 的余弦数学、稳定排序与统一结果契约。"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.evaluator import evaluate_retriever
from src.evaluation.tasks import load_tasks_jsonl
from src.retrieval.corpus import PaperCorpus
from src.retrieval.dense_retriever import DenseRetriever, cosine_similarities
from src.retrieval.embedding import TextEmbedder
from src.retrieval.testing import HashingTextEmbedder
from src.retrieval.types import RetrievalSource


FIXTURES = Path(__file__).parent / "fixtures"


class ConstantEmbedder(TextEmbedder):
    """产生完全相同分数以验证 corpus 稳定 tie-break。"""

    @property
    def dimension(self) -> int:
        return 2

    @property
    def normalize_embeddings(self) -> bool:
        return True

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))


def test_cosine_similarity_and_zero_vector() -> None:
    """正交向量得零分，零 query 安全返回零且无 NaN。"""

    documents = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float32)
    assert np.allclose(cosine_similarities(np.array([1.0, 0.0]), documents), [1, 0, 0])
    zero = cosine_similarities(np.zeros(2), documents)
    assert np.array_equal(zero, np.zeros(3))
    assert np.all(np.isfinite(zero))


def test_dense_top_k_source_and_safe_truncation() -> None:
    """明显词项查询应稳定命中，并输出 dense source 与 1-based rank。"""

    corpus = PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl")
    retriever = DenseRetriever(corpus, HashingTextEmbedder(dimension=512))
    results = retriever.retrieve("BM25 lexical document ranking", top_k=100)
    assert len(results) == len(corpus)
    assert results[0].paper_id == "p-bm25"
    assert results[0].rank == 1
    assert all(result.source is RetrievalSource.DENSE for result in results)
    assert len({result.paper_id for result in results}) == len(results)


def test_dense_stable_tie_uses_corpus_order() -> None:
    """全部相同分数时必须保持 JSONL 语料顺序。"""

    corpus = PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl")
    retriever = DenseRetriever(corpus, ConstantEmbedder())
    ids = [result.paper_id for result in retriever.retrieve("query", 3)]
    assert ids == [paper.paper_id for paper in list(corpus)[:3]]


def test_dense_rejects_empty_query_and_bad_top_k() -> None:
    """空查询和非正 top_k 必须拒绝。"""

    corpus = PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl")
    retriever = DenseRetriever(corpus, HashingTextEmbedder())
    with pytest.raises(ValueError):
        retriever.retrieve("   ")
    with pytest.raises(ValueError):
        retriever.retrieve("query", 0)


def test_existing_evaluator_accepts_dense_without_changes() -> None:
    """统一 evaluate_retriever 应直接接受 DenseRetriever。"""

    corpus = PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl")
    tasks = load_tasks_jsonl(FIXTURES / "tasks.jsonl")
    result = evaluate_retriever(DenseRetriever(corpus, HashingTextEmbedder()), tasks, 10)
    assert result.num_tasks == len(tasks)


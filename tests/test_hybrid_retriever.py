"""测试 Hybrid 两路召回、RRF 去重、来源追溯及 Evaluator 兼容性。"""

from pathlib import Path

from src.evaluation.evaluator import evaluate_retriever
from src.evaluation.comparison import compare_retrievers
from src.evaluation.tasks import load_tasks_jsonl
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.corpus import PaperCorpus
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.hybrid_retriever import HybridConfig, HybridRetriever
from src.retrieval.testing import HashingTextEmbedder
from src.retrieval.types import RetrievalSource


FIXTURES = Path(__file__).parent / "fixtures"


def _hybrid() -> tuple[HybridRetriever, PaperCorpus]:
    """构造使用真实 BM25 和测试 Hash embedding 的离线 Hybrid。"""

    corpus = PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl")
    bm25 = BM25Retriever(corpus)
    dense = DenseRetriever(corpus, HashingTextEmbedder(dimension=256))
    hybrid = HybridRetriever(
        bm25,
        dense,
        HybridConfig(bm25_top_n=8, dense_top_n=8, final_top_k=6),
    )
    return hybrid, corpus


def test_hybrid_merges_without_duplicates_and_keeps_metadata() -> None:
    """融合结果必须去重并保留两路 rank/score 和 rrf_score。"""

    hybrid, _ = _hybrid()
    results = hybrid.retrieve("dense retrieval", top_k=6)
    assert len({result.paper_id for result in results}) == len(results)
    assert all(result.source is RetrievalSource.RRF for result in results)
    expected_keys = {"bm25_rank", "bm25_score", "dense_rank", "dense_score", "rrf_score"}
    assert all(expected_keys <= set(result.metadata) for result in results)


def test_existing_evaluator_accepts_hybrid_without_changes() -> None:
    """统一 Evaluator 应直接接受 HybridRetriever。"""

    hybrid, _ = _hybrid()
    tasks = load_tasks_jsonl(FIXTURES / "tasks.jsonl")
    assert evaluate_retriever(hybrid, tasks, 6).num_tasks == len(tasks)


def test_comparison_contains_metrics_and_per_task_diagnostics() -> None:
    """三路 comparison 应复用 Evaluator 并记录每个任务的首个相关排名。"""

    corpus = PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl")
    tasks = load_tasks_jsonl(FIXTURES / "tasks.jsonl")
    bm25 = BM25Retriever(corpus)
    dense = DenseRetriever(corpus, HashingTextEmbedder(dimension=256))
    hybrid = HybridRetriever(
        bm25,
        dense,
        HybridConfig(bm25_top_n=10, dense_top_n=10, final_top_k=10),
    )
    report = compare_retrievers(
        {"bm25": bm25, "dense": dense, "hybrid": hybrid}, tasks, 10
    )
    assert set(report["metrics"]) == {"bm25", "dense", "hybrid"}
    assert len(report["per_task"]) == len(tasks)
    assert {"retrieved_ids", "first_relevant_rank"} <= set(report["per_task"][0]["dense"])

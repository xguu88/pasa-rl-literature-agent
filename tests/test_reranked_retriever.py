"""测试候选召回深度、最终截断与统一 Evaluator 兼容性。"""

from pathlib import Path

from src.evaluation.evaluator import evaluate_retriever
from src.evaluation.tasks import load_tasks_jsonl
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.corpus import PaperCorpus
from src.retrieval.cross_encoder_reranker import CrossEncoderReranker
from src.retrieval.reranked_retriever import RerankedRetriever, RerankedRetrieverConfig
from src.retrieval.testing import DeterministicPairScorer


FIXTURES = Path(__file__).parent / "fixtures"


class RecordingBM25Retriever(BM25Retriever):
    """仅在测试中记录调用深度的标准 BM25 Retriever。"""

    def __init__(self, corpus: PaperCorpus) -> None:
        super().__init__(corpus)
        self.requested_top_k: int | None = None

    def retrieve(self, query: str, top_k: int = 10):  # type: ignore[no-untyped-def]
        """记录 top_k 后复用真实 BM25 实现。"""

        self.requested_top_k = top_k
        return super().retrieve(query, top_k)


def test_reranked_retriever_uses_candidate_top_n_and_final_top_k() -> None:
    """基础召回固定取 candidate_top_n，输出受 final_top_k 限制。"""

    corpus = PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl")
    base = RecordingBM25Retriever(corpus)
    retriever = RerankedRetriever(
        base,
        CrossEncoderReranker(corpus, DeterministicPairScorer()),
        RerankedRetrieverConfig(candidate_top_n=8, final_top_k=4),
    )
    assert len(retriever.retrieve("retrieval", top_k=10)) == 4
    assert base.requested_top_k == 8


def test_full_reranking_preserves_candidate_set_before_final_truncation() -> None:
    """完整 Top-N 重排只能改变顺序，最终截断前 paper set 必须完全一致。"""

    corpus = PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl")
    retriever = RerankedRetriever(
        BM25Retriever(corpus),
        CrossEncoderReranker(corpus, DeterministicPairScorer()),
        RerankedRetrieverConfig(candidate_top_n=8, final_top_k=4),
    )
    before, after = retriever.retrieve_with_candidates("retrieval")
    assert len(before) == len(after) == 8
    assert {item.paper_id for item in before} == {item.paper_id for item in after}


def test_existing_evaluator_accepts_reranked_retriever() -> None:
    """禁止新增评估分叉，统一 evaluate_retriever 必须直接兼容。"""

    corpus = PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl")
    tasks = load_tasks_jsonl(FIXTURES / "tasks.jsonl")
    retriever = RerankedRetriever(
        BM25Retriever(corpus),
        CrossEncoderReranker(corpus, DeterministicPairScorer()),
        RerankedRetrieverConfig(candidate_top_n=10, final_top_k=10),
    )
    assert evaluate_retriever(retriever, tasks, top_k=10).num_tasks == len(tasks)

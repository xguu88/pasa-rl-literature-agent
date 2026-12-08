"""提供完全离线的 Environment 共享测试夹具。"""

from pathlib import Path

import pytest

from src.environment.capabilities import EnvironmentCapabilities
from src.environment.config import EnvironmentConfig
from src.environment.literature_env import LiteratureEnvironment
from src.evaluation.tasks import RetrievalTask, load_tasks_jsonl
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.corpus import PaperCorpus
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.hybrid_retriever import HybridConfig, HybridRetriever
from src.retrieval.testing import HashingTextEmbedder


FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_corpus() -> PaperCorpus:
    """加载 10 篇人工论文语料。"""

    return PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl")


@pytest.fixture
def fixture_tasks() -> list[RetrievalTask]:
    """加载 6 条人工检索任务。"""

    return load_tasks_jsonl(FIXTURES / "tasks.jsonl")


@pytest.fixture
def fixture_environment(fixture_corpus: PaperCorpus) -> LiteratureEnvironment:
    """构建使用真实 BM25 与测试 Hash Dense 的离线 SciFact 风格环境。"""

    bm25 = BM25Retriever(fixture_corpus)
    dense = DenseRetriever(fixture_corpus, HashingTextEmbedder(dimension=256))
    hybrid = HybridRetriever(
        bm25,
        dense,
        HybridConfig(bm25_top_n=10, dense_top_n=10, final_top_k=10),
    )
    return LiteratureEnvironment(
        fixture_corpus,
        bm25,
        dense,
        hybrid_retriever=hybrid,
        config=EnvironmentConfig(max_steps=8, max_searches=4, max_reads=3),
        capabilities=EnvironmentCapabilities.scifact(),
    )

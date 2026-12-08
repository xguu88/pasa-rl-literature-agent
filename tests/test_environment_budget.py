"""测试 max_steps、max_searches 和预算终止惩罚。"""

from src.agent.actions import ActionType, AgentAction
from src.environment.capabilities import EnvironmentCapabilities
from src.environment.config import EnvironmentConfig
from src.environment.literature_env import LiteratureEnvironment
from src.evaluation.tasks import RetrievalTask
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.corpus import PaperCorpus
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.testing import HashingTextEmbedder


def _budget_environment(corpus: PaperCorpus) -> LiteratureEnvironment:
    """构造严格两步、一次搜索预算的离线环境。"""

    return LiteratureEnvironment(
        corpus,
        BM25Retriever(corpus),
        DenseRetriever(corpus, HashingTextEmbedder()),
        config=EnvironmentConfig(max_steps=2, max_searches=1, max_reads=1),
        capabilities=EnvironmentCapabilities.scifact(),
    )


def test_search_budget_exceeded_terminates(fixture_corpus: PaperCorpus) -> None:
    """第二次搜索超过 max_searches，消耗 step、立即 done 并产生 budget penalty。"""

    environment = _budget_environment(fixture_corpus)
    task = RetrievalTask("t", "BM25 lexical ranking", ["p-bm25"])
    environment.reset(task)
    environment.step(AgentAction(ActionType.KEYWORD_SEARCH, query=task.question, top_k=5))
    state, observation, _, done, info = environment.step(
        AgentAction(ActionType.SEMANTIC_SEARCH, query=task.question, top_k=5)
    )
    assert done and state.termination_reason == "max_searches"
    assert not observation.valid_action
    assert info["reward_components"]["budget_penalty"] < 0


def test_max_steps_terminates_after_second_action(fixture_corpus: PaperCorpus) -> None:
    """达到 max_steps 后立即终止并保存预算惩罚。"""

    environment = _budget_environment(fixture_corpus)
    environment.reset(RetrievalTask("t", "query", ["p-bm25"]))
    environment.step(AgentAction(ActionType.REWRITE_QUERY, query="one"))
    state, _, _, done, info = environment.step(
        AgentAction(ActionType.REWRITE_QUERY, query="two")
    )
    assert done and state.termination_reason == "max_steps"
    assert info["reward_components"]["budget_penalty"] < 0


def test_read_budget_exceeded_terminates(fixture_corpus: PaperCorpus) -> None:
    """超过 max_reads 时不重复返回正文，并立即预算终止。"""

    environment = _budget_environment(fixture_corpus)
    environment.reset(RetrievalTask("t", "query", ["p-bm25"]))
    environment.step(AgentAction(ActionType.READ_PAPER, paper_id="p-bm25"))
    state, observation, _, done, info = environment.step(
        AgentAction(ActionType.READ_PAPER, paper_id="p-rl")
    )
    assert done and state.termination_reason == "max_reads"
    assert observation.read_paper is None and not observation.valid_action
    assert info["reward_components"]["budget_penalty"] < 0

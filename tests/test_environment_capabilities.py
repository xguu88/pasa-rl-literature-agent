"""测试 SciFact 能力声明和禁用动作的非崩溃拒绝。"""

from src.agent.actions import ActionType, AgentAction, CitationDirection
from src.environment.capabilities import EnvironmentCapabilities
from src.environment.literature_env import LiteratureEnvironment
from src.evaluation.tasks import RetrievalTask


def test_scifact_capabilities_are_explicit() -> None:
    """SciFact 不具备真实 citation edges，且默认不启用效果退化的 reranker。"""

    caps = EnvironmentCapabilities.scifact()
    assert caps.rewrite_query and caps.keyword_search and caps.semantic_search
    assert caps.read_paper and caps.stop
    assert not caps.rerank and not caps.expand_citation


def test_disabled_actions_consume_step_and_return_negative_reward(
    fixture_environment: LiteratureEnvironment,
) -> None:
    """Rerank/ExpandCitation disabled 时不抛异常，但各消耗一个 step。"""

    fixture_environment.reset(RetrievalTask("t", "query", ["p-bm25"]))
    state, observation, reward, done, _ = fixture_environment.step(
        AgentAction(ActionType.RERANK, candidate_ids=["p-bm25"])
    )
    assert state.step == 1 and not observation.valid_action and reward < 0 and not done
    state, observation, reward, _, _ = fixture_environment.step(
        AgentAction(
            ActionType.EXPAND_CITATION,
            paper_id="p-bm25",
            direction=CitationDirection.REFERENCES,
        )
    )
    assert state.step == 2 and not observation.valid_action and reward < 0


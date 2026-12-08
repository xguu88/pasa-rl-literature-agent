"""测试 HybridSearch 协议、解析和真实 RRF Environment 执行。"""

from src.agent.actions import ActionType, AgentAction
from src.agent.parser import parse_action
from src.environment.literature_env import LiteratureEnvironment
from src.evaluation.tasks import RetrievalTask
from src.retrieval.types import RetrievalSource


def test_hybrid_action_schema_parse_and_validate() -> None:
    """HybridSearch 必须使用 query，top_k 可选且 target 可严格解析。"""

    action = parse_action('{"action":"HybridSearch","query":"academic retrieval","top_k":20}')
    assert action.action is ActionType.HYBRID_SEARCH
    assert action.query == "academic retrieval" and action.top_k == 20


def test_hybrid_environment_uses_rrf_ranking(
    fixture_environment: LiteratureEnvironment,
) -> None:
    """Environment 候选必须直接等于 HybridRetriever 的 RRF ranking。"""

    task = RetrievalTask("hybrid", "retrieval augmented generation", ["p-rag"])
    fixture_environment.reset(task)
    state, observation, _, _, _ = fixture_environment.step(
        AgentAction(ActionType.HYBRID_SEARCH, query=task.question, top_k=10)
    )
    assert observation.retrieved_results
    assert all(item.source is RetrievalSource.RRF for item in observation.retrieved_results)
    assert state.candidate_paper_ids == [
        item.paper_id for item in observation.retrieved_results
    ]


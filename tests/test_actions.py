"""测试八种结构化动作的合法与非法参数组合。"""

import pytest

from src.agent.actions import ActionType, AgentAction, CitationDirection
from src.agent.exceptions import InvalidActionError, MissingActionArgumentError
from src.agent.validator import validate_action


@pytest.mark.parametrize(
    "action",
    [
        AgentAction(ActionType.REWRITE_QUERY, query="new query"),
        AgentAction(ActionType.KEYWORD_SEARCH, query="keyword", top_k=10),
        AgentAction(ActionType.SEMANTIC_SEARCH, query="semantic", top_k=5),
        AgentAction(ActionType.HYBRID_SEARCH, query="hybrid", top_k=20),
        AgentAction(ActionType.RERANK, candidate_ids=["p1", "p2"], top_k=1),
        AgentAction(
            ActionType.EXPAND_CITATION,
            paper_id="p1",
            direction=CitationDirection.REFERENCES,
        ),
        AgentAction(ActionType.READ_PAPER, paper_id="p1"),
        AgentAction(ActionType.STOP, candidate_ids=["p1"]),
    ],
)
def test_all_action_types_are_valid(action: AgentAction) -> None:
    """八种动作的标准参数组合都应通过。"""

    validate_action(action)


def test_missing_query_is_distinct_error() -> None:
    """缺少 query 应抛出专门的缺参异常。"""

    with pytest.raises(MissingActionArgumentError):
        validate_action(AgentAction(ActionType.SEMANTIC_SEARCH))


def test_rerank_rejects_empty_candidates() -> None:
    """Rerank 不能在空候选集上运行。"""

    with pytest.raises(InvalidActionError):
        validate_action(AgentAction(ActionType.RERANK))


def test_irrelevant_argument_is_rejected() -> None:
    """动作数据类也必须拒绝不属于该动作的非空参数。"""

    with pytest.raises(InvalidActionError):
        validate_action(AgentAction(ActionType.READ_PAPER, paper_id="p1", query="unused"))

"""Deterministic audits for implicit online self-check instructions and isolation."""

import pytest

from src.agent.actions import ActionType, AgentAction
from src.agent.exceptions import InvalidActionError
from src.agent.prompts import build_system_prompt
from src.agent.state import AgentState
from src.agent.validator import validate_action_payload
from src.environment.capabilities import EnvironmentCapabilities
from src.inference.online_prompt import ONLINE_SYSTEM_PROMPT, serialize_online_agent_prompt
from src.retrieval.online.models import OnlinePaperCandidate


def _candidate(
    domain: str,
    *,
    candidate_type: str = "paper",
    snippet: str = "Directly relevant academic evidence.",
) -> OnlinePaperCandidate:
    return OnlinePaperCandidate(
        id=f"id-{domain}",
        title=f"Relevant work from {domain}",
        url=f"https://{domain}/paper",
        snippet=snippet,
        source=domain,
        domain=domain,
        rank=2,
        query_used="improved retrieval query",
        candidate_type=candidate_type,  # type: ignore[arg-type]
        search_rank=2,
        recommended_rank=1,
        academic_score=100,
    )


def test_online_system_prompt_contains_all_implicit_self_check_rules() -> None:
    lowered = ONLINE_SYSTEM_PROMPT.lower()
    for required in (
        "before choosing stop",
        "evidence is sufficient",
        "relevance",
        "academic quality",
        "coverage",
        "diversity and duplicates",
        "search improvement potential",
        "search cost",
        "api calls",
        "latency",
        "information gain",
    ):
        assert required in lowered
    assert "no required minimum number of searches" in lowered
    assert "strong, diverse, directly relevant academic evidence may justify stop" in lowered


def test_insufficient_evidence_prompt_does_not_reduce_decision_to_candidate_count() -> None:
    state = AgentState(
        "online",
        "reinforcement learning for LLM retrieval agents",
        "reinforcement learning for LLM retrieval agents",
        seen_queries=["reinforcement learning retrieval"],
        metadata={"max_searches": 3, "max_serper_requests": 3},
    )
    candidates = [
        _candidate("github.com", candidate_type="related_resource"),
        _candidate("medium.com", candidate_type="related_resource"),
        _candidate("example.com", candidate_type="related_resource", snippet="Generic RAG article"),
    ]
    prompt = serialize_online_agent_prompt(state, candidates, None)
    assert "academic quality" in ONLINE_SYSTEM_PROMPT.lower()
    assert "coverage" in ONLINE_SYSTEM_PROMPT.lower()
    assert "search improvement" in ONLINE_SYSTEM_PROMPT.lower()
    assert "search cost" in ONLINE_SYSTEM_PROMPT.lower()
    assert '"candidate_type": "related_resource"' in prompt


def test_visible_evidence_is_bounded_and_contains_decision_fields() -> None:
    state = AgentState(
        "online",
        "original question",
        "refined question",
        max_steps=4,
        step=1,
        search_count=1,
        seen_queries=["first query"],
        action_history=[AgentAction(ActionType.KEYWORD_SEARCH, query="first query")],
        metadata={"max_searches": 3, "max_serper_requests": 3},
    )
    candidates = [
        _candidate("arxiv.org", snippet=(f"snippet-{index}-" + "x" * 500))
        for index in range(9)
    ]
    prompt = serialize_online_agent_prompt(
        state,
        candidates,
        {
            "action_type": "KeywordSearch",
            "query_used": "first query",
            "results_count": 10,
            "candidates_added": 8,
            "results": [{"title": "RAW SERPER RESULT MUST NOT APPEAR"}],
            "reward": 999,
        },
    )
    for visible in (
        "Original research question",
        "Current query",
        "Remaining budget",
        "Search queries already used",
        "Previous actions",
        '"title"',
        '"domain"',
        '"candidate_type"',
        '"snippet"',
        '"query_used"',
        '"recommended_rank"',
        '"search_rank"',
    ):
        assert visible in prompt
    assert "snippet-7" in prompt and "snippet-8" not in prompt
    assert "RAW SERPER RESULT MUST NOT APPEAR" not in prompt
    assert "x" * 351 not in prompt


def test_self_check_exposes_distribution_constraints_pending_queries_and_budget() -> None:
    state = AgentState(
        "online", "complex question", "first query", max_steps=4, step=1,
        search_count=1, seen_queries=["first query"],
        metadata={
            "max_searches": 3, "max_serper_requests": 3, "max_openalex_requests": 6,
            "query_plan": {
                "core_concepts": ["LLM search agents", "search cost"],
                "methods": ["reinforcement learning"], "datasets": [], "domains": [],
                "time_constraints": [], "venue_constraints": [],
                "other_constraints": ["stopping criteria"],
                "subqueries": ["first query", "complementary stopping query"],
            },
        },
    )
    candidates = [_candidate("arxiv.org")]
    candidates[0].relevance_level = "relevant"
    candidates[0].relevance_score = 0.6
    prompt = serialize_online_agent_prompt(state, candidates, None)
    for required in (
        "Coverage and evidence summary", "relevance_distribution",
        "explicit_query_constraints", "executed_queries",
        "planned_subqueries_not_yet_executed", "complementary stopping query",
        "maximum_openalex_requests",
    ):
        assert required in prompt


def test_online_prompt_has_no_ground_truth_or_reward_leakage() -> None:
    prompt = serialize_online_agent_prompt(
        AgentState("online", "question", "question"), [], None
    ).lower()
    for forbidden in (
        "qrels",
        "relevant_paper_ids",
        "benchmark success",
        "ppo reward",
        "reward_components",
        "recall",
        "mrr",
    ):
        assert forbidden not in prompt


def test_action_schema_has_no_self_check_or_reasoning_fields() -> None:
    assert "SelfCheck" not in {item.value for item in ActionType}
    assert "Reflect" not in {item.value for item in ActionType}
    with pytest.raises(InvalidActionError):
        validate_action_payload({"action": "Stop", "reasoning": "private"})
    with pytest.raises(InvalidActionError):
        validate_action_payload({"action": "Stop", "self_check": {}})


def test_scifact_system_prompt_does_not_receive_online_self_check_instruction() -> None:
    scifact_prompt = build_system_prompt(EnvironmentCapabilities.scifact()).lower()
    assert "before choosing stop" not in scifact_prompt
    assert "search improvement potential" not in scifact_prompt
    assert "self-check" not in scifact_prompt

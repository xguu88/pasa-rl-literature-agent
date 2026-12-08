"""Online environment tests prove memory/budget behavior without qrels."""

import httpx

from src.agent.actions import ActionType, AgentAction
from src.environment.online_literature_env import OnlineLiteratureEnvironment
from src.retrieval.online.academic_search import AcademicSearch
from src.retrieval.online.serper_client import SerperClient


def _environment(responses: list[dict], *, max_steps: int = 4, max_searches: int = 3):
    index = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal index
        payload = responses[min(index, len(responses) - 1)]
        index += 1
        return httpx.Response(200, json=payload)

    client = SerperClient(
        "test-secret",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        network_retries=0,
    )
    return OnlineLiteratureEnvironment(
        AcademicSearch(client), max_steps=max_steps, max_searches=max_searches
    )


def test_candidate_accumulation_and_url_dedup() -> None:
    env = _environment(
        [
            {"organic": [{"title": "One", "link": "https://arxiv.org/abs/1?utm_source=x", "position": 3}]},
            {"organic": [
                {"title": "One again", "link": "https://arxiv.org/abs/1", "position": 1},
                {"title": "Two", "link": "https://openreview.net/forum?id=2", "position": 2},
            ]},
        ]
    )
    env.reset("question")
    env.step(AgentAction(ActionType.KEYWORD_SEARCH, query="query one", top_k=10))
    state, observation, reward, done, info = env.step(
        AgentAction(ActionType.KEYWORD_SEARCH, query="query two", top_k=10)
    )
    assert len(env.final_candidates()) == 2
    first = next(item for item in env.final_candidates() if "arxiv" in item.url)
    assert first.queries_seen_in == ["query one", "query two"]
    assert first.best_rank == 1
    assert observation.candidates_added == 1
    assert reward == 0.0 and info["benchmark_reward"] is None
    assert not done and state.search_count == 2


def test_max_search_budget_never_calls_backend_again() -> None:
    env = _environment([{"organic": []}], max_steps=4, max_searches=1)
    env.reset("question")
    env.step(AgentAction(ActionType.KEYWORD_SEARCH, query="one"))
    state, observation, _, done, _ = env.step(
        AgentAction(ActionType.KEYWORD_SEARCH, query="two")
    )
    assert done and state.termination_reason == "max_searches"
    assert observation.error == "search_budget_exhausted"
    assert env.serper_requests == 1


def test_duplicate_query_diagnostic_does_not_change_search_execution() -> None:
    env = _environment([{"organic": []}, {"organic": []}])
    env.reset("question")
    env.step(AgentAction(ActionType.KEYWORD_SEARCH, query="same query"))
    state, observation, _, _, _ = env.step(
        AgentAction(ActionType.KEYWORD_SEARCH, query="same query")
    )
    assert observation.message == "Serper search complete"
    assert state.search_count == 2
    assert state.seen_queries == ["same query"]
    assert env.duplicate_query_count == 1


def test_online_state_contains_no_ground_truth_fields() -> None:
    env = _environment([{"organic": []}])
    state, _ = env.reset("question")
    serialized = state.to_dict()
    assert "relevant_paper_ids" not in serialized
    assert "qrels" not in serialized


def test_final_ranking_preserves_search_rank_and_adds_continuous_recommendation_rank() -> None:
    env = _environment([
        {"organic": [
            {"title": "Resource", "link": "https://github.com/example/list", "snippet": "awesome list", "position": 1},
            {"title": "Lower search rank paper", "link": "https://arxiv.org/abs/8", "snippet": "paper", "position": 8},
            {"title": "Higher search rank paper", "link": "https://nature.com/articles/2", "snippet": "research", "position": 2},
        ]}
    ])
    env.reset("question")
    env.step(AgentAction(ActionType.KEYWORD_SEARCH, query="query"))
    serialized = [candidate.to_dict() for candidate in env.final_candidates()]
    assert [item["recommended_rank"] for item in serialized] == [1, 2, 3]
    assert [item["domain"] for item in serialized] == ["nature.com", "arxiv.org", "github.com"]
    assert [item["search_rank"] for item in serialized] == [2, 8, 1]
    assert all(item["rank"] == item["search_rank"] for item in serialized)
    assert [item["academic_score"] for item in serialized] == sorted(
        [item["academic_score"] for item in serialized], reverse=True
    )

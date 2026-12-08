"""Online retry and API contract tests with no model load or network credits."""

import httpx
from fastapi.testclient import TestClient

from src.agent.actions import ActionType, AgentAction
from src.api.app import create_app
from src.api.dependencies import AppServices
from src.environment.online_literature_env import OnlineLiteratureEnvironment
from src.inference.model_registry import ModelRegistry
from src.inference.online_runner import OnlineInferenceRunner
from src.inference.policy import ActionDecision, AgentPolicy
from src.retrieval.online.academic_search import AcademicSearch
from src.retrieval.online.serper_client import SerperClient


class SequencePolicy(AgentPolicy):
    def __init__(self, decisions: list[ActionDecision]) -> None:
        self.decisions = decisions

    def generate_action(self, state, messages):
        return self.decisions.pop(0)


def _environment(max_steps: int = 4) -> OnlineLiteratureEnvironment:
    payload = {"organic": [{"title": "A paper", "link": "https://arxiv.org/abs/1", "snippet": "real snippet", "position": 1}]}
    client = SerperClient(
        "test-secret",
        client=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))),
        network_retries=0,
    )
    return OnlineLiteratureEnvironment(AcademicSearch(client), max_steps=max_steps)


def _invalid(text: str = "not json") -> ActionDecision:
    return ActionDecision(AgentAction(ActionType.KEYWORD_SEARCH, query=None), text, False, "invalid")


def _valid(action: AgentAction) -> ActionDecision:
    return ActionDecision(action, str(action.to_dict()), True)


def test_base_invalid_json_retry_then_valid_action() -> None:
    policy = SequencePolicy([
        _invalid(),
        _valid(AgentAction(ActionType.KEYWORD_SEARCH, query="academic retrieval")),
        _valid(AgentAction(ActionType.STOP)),
    ])
    result = OnlineInferenceRunner(_environment(), policy).run_query("question")
    assert [step.action["action"] for step in result.trajectory] == ["KeywordSearch", "Stop"]
    assert result.metrics["invalid_action_count"] == 1
    assert result.metrics["invalid_retry_count"] == 1
    assert result.final_candidates[0]["snippet"] == "real snippet"


def test_second_invalid_json_gracefully_stops() -> None:
    result = OnlineInferenceRunner(
        _environment(), SequencePolicy([_invalid("bad one"), _invalid("bad two")])
    ).run_query("question")
    assert result.terminated
    assert result.trajectory[0].action == {"action": "InvalidAction"}
    assert result.trajectory[0].observation["message"] == "Model output invalid"
    assert result.metrics["invalid_action_count"] == 2


def test_online_api_success_null_no_benchmark_metrics_or_secret() -> None:
    registry = ModelRegistry()
    registry.register(
        "base",
        SequencePolicy([
            _valid(AgentAction(ActionType.KEYWORD_SEARCH, query="paper")),
            _valid(AgentAction(ActionType.STOP)),
        ]),
    )
    registry.mark_unavailable("sft", "checkpoint not available")
    registry.mark_unavailable("ppo", "checkpoint not available")
    services = AppServices(
        registry, _environment, "base", "online", True, True
    )
    client = TestClient(create_app(services))
    health = client.get("/api/health").json()
    assert health == {
        "status": "ok",
        "model_mode": "base",
        "retrieval_mode": "online",
        "base_model_loaded": True,
        "serper_configured": True,
    }
    assert "key" not in str(health).lower()
    models = client.get("/api/models").json()
    assert models["mode"] == "online"
    assert models["models"][0]["available"] is True
    assert all(not item["available"] for item in models["models"][1:])
    payload = client.post(
        "/api/agent/run",
        json={"query": "research question", "model": "base", "max_steps": 4},
    ).json()
    assert payload["mode"] == "online" and payload["success"] is None
    assert "recall" not in payload["metrics"] and "mrr" not in payload["metrics"]
    assert "reward" not in payload["metrics"]
    assert payload["final_candidates"][0]["url"].startswith("https://")
    candidate = payload["final_candidates"][0]
    assert candidate["candidate_type"] == "paper"
    assert candidate["recommended_rank"] == 1
    assert candidate["search_rank"] == candidate["rank"] == 1
    assert {"id", "title", "url", "snippet", "domain", "rank"} <= candidate.keys()
    assert "test-secret" not in str(payload)
    assert payload["metrics"]["searches_before_stop"] == 1
    assert payload["metrics"]["unique_queries"] == 1
    assert payload["metrics"]["duplicate_query_count"] == 0
    assert payload["metrics"]["paper_candidate_count"] == 1
    assert payload["metrics"]["related_resource_count"] == 0
    diagnostics = payload["query_plan_diagnostics"]
    assert diagnostics["planner_fallback_used"] is True
    assert "raw_output" not in diagnostics
    for key in (
        "query_plan_latency_ms", "policy_generation_latency_ms", "openalex_latency_ms",
        "serper_latency_ms", "rerank_latency_ms", "organizer_latency_ms", "total_latency_ms",
    ):
        assert key in payload["cost_metrics"]

"""Competition-alignment tests; all external HTTP and model scores are mocked."""

from __future__ import annotations

import httpx
import pytest

from src.inference.query_plan import fallback_query_plan, parse_query_plan, QueryPlanner
from src.inference.result_organizer import organize_results, ResultOrganizerConfig
from src.inference.online_prompt import ONLINE_SYSTEM_PROMPT, serialize_online_agent_prompt
from src.inference.online_runner import OnlineInferenceRunner
from src.inference.policy import ActionDecision, AgentPolicy, QwenAgentPolicy, TextGeneration
from src.environment.online_literature_env import OnlineLiteratureEnvironment
from src.agent.actions import ActionType, AgentAction, CitationDirection
from src.agent.state import AgentState
from src.retrieval.online.academic_search import AcademicSearch
from src.retrieval.online.models import OnlinePaperCandidate, normalize_doi, normalize_title
from src.retrieval.online.openalex_client import (
    OpenAlexClient, OpenAlexRateLimitError, OpenAlexResponseError, OpenAlexServiceError,
    reconstruct_abstract,
)
from src.retrieval.online.paper_reranker import OnlinePaperReranker
from src.retrieval.online.serper_client import SerperClient
from src.retrieval.testing import DeterministicPairScorer


def _work(identifier: str = "W1", title: str = "Retrieval Agents") -> dict:
    return {
        "id": f"https://openalex.org/{identifier}", "title": title,
        "doi": "https://doi.org/10.1/test", "publication_year": 2024,
        "publication_date": "2024-01-02", "cited_by_count": 42,
        "primary_location": {"landing_page_url": f"https://doi.org/10.1/{identifier.lower()}", "source": {"display_name": "Test Journal"}},
        "authorships": [{"author": {"display_name": "Ada Author"}}],
        "abstract_inverted_index": {"retrieval": [0], "agent": [1]},
        "referenced_works": ["https://openalex.org/W9"],
    }


def _openalex(handler) -> OpenAlexClient:
    return OpenAlexClient(client=httpx.Client(transport=httpx.MockTransport(handler)), network_retries=0)


def _candidate(title: str, score: int = 0, *, year: int = 2024, citations: int = 0) -> OnlinePaperCandidate:
    return OnlinePaperCandidate(
        id="openalex-W" + str(abs(hash(title))), title=title, url="https://openalex.org/W1",
        snippet=title, source="openalex", domain="openalex.org", rank=1,
        query_used="q", queries_seen_in=["q"], best_rank=1, search_rank=1,
        candidate_type="paper", publication_year=year, citation_count=citations,
        external_ids={"openalex_id": "W" + str(abs(hash(title)))}, academic_score=score,
    )


def test_reconstruct_openalex_abstract_order() -> None:
    assert reconstruct_abstract({"world": [1], "hello": [0]}) == "hello world"


def test_openalex_search_maps_real_metadata() -> None:
    client = _openalex(lambda request: httpx.Response(200, json={"meta": {}, "results": [_work()]}, request=request))
    item = client.search("q")[0]
    assert item.authors == ["Ada Author"] and item.abstract == "retrieval agent"
    assert item.venue == "Test Journal" and item.citation_count == 42
    assert item.external_ids["openalex_id"] == "W1"


def test_openalex_search_uses_official_parameter_name() -> None:
    def handler(request):
        assert "per_page=7" in str(request.url)
        return httpx.Response(200, json={"results": []}, request=request)
    assert _openalex(handler).search("q", per_page=7) == []


@pytest.mark.parametrize("status,error", [(429, OpenAlexRateLimitError), (500, OpenAlexServiceError), (403, OpenAlexServiceError)])
def test_openalex_http_errors(status: int, error: type[Exception]) -> None:
    client = _openalex(lambda request: httpx.Response(status, request=request))
    with pytest.raises(error):
        client.search("q")


def test_openalex_malformed_json() -> None:
    client = _openalex(lambda request: httpx.Response(200, text="not-json", request=request))
    with pytest.raises(OpenAlexResponseError):
        client.search("q")


def test_openalex_timeout_is_bounded() -> None:
    def timeout(request):
        raise httpx.ReadTimeout("slow", request=request)
    client = _openalex(timeout)
    with pytest.raises(OpenAlexServiceError):
        client.search("q")
    assert client.request_count == 1


def test_openalex_reference_expansion_uses_returned_ids() -> None:
    calls = []
    def handler(request):
        calls.append(str(request.url))
        payload = {"results": [_work()] if len(calls) == 1 else [_work("W9", "Reference")]}
        return httpx.Response(200, json=payload, request=request)
    items = _openalex(handler).expand("W1", "references")
    assert items[0].title == "Reference" and "openalex%3AW9" in calls[1]


def test_openalex_cited_by_expansion() -> None:
    seen = []
    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(200, json={"results": [_work("W2")]}, request=request)
    assert _openalex(handler).expand("W1", "citations")[0].external_ids["openalex_id"] == "W2"
    assert "cites%3AW1" in seen[0]


def test_normalizers_are_stable() -> None:
    assert normalize_doi("https://doi.org/10.1000/ABC") == "10.1000/abc"
    assert normalize_title("  Retrieval-Agent: Study! ") == "retrieval agent study"


def test_academic_search_merges_openalex_and_serper_by_title() -> None:
    oa = _openalex(lambda request: httpx.Response(200, json={"results": [_work()]}, request=request))
    serper_payload = {"organic": [{"title": "Retrieval Agents", "link": "https://arxiv.org/abs/1", "position": 1}]}
    serper = SerperClient("secret", client=httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=serper_payload, request=request))), network_retries=0)
    items = AcademicSearch(serper, openalex_client=oa).search("q")
    assert len(items) == 1 and items[0].external_ids["openalex_id"] == "W1"


def test_academic_search_openalex_survives_serper_failure() -> None:
    oa = _openalex(lambda request: httpx.Response(200, json={"results": [_work()]}, request=request))
    serper = SerperClient("secret", client=httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(500, request=request))), network_retries=0)
    assert AcademicSearch(serper, openalex_client=oa).search("q")[0].source == "openalex"


def test_query_plan_strict_schema() -> None:
    text = '{"original_query":"q","research_intent":"find papers","core_concepts":["retrieval"],"methods":[],"datasets":[],"domains":[],"time_constraints":[],"venue_constraints":[],"other_constraints":[],"subqueries":["q1"]}'
    assert parse_query_plan(text, "q").subqueries == ["q1"]


def test_query_plan_accepts_json_fenced_block() -> None:
    text = '```json\n{"original_query":"q","research_intent":"find","core_concepts":["agents"],"methods":[],"datasets":[],"domains":[],"time_constraints":[],"venue_constraints":[],"other_constraints":[],"subqueries":["q"]}\n```'
    assert parse_query_plan(text, "q").core_concepts == ["agents"]


def test_query_plan_accepts_extra_text_around_json() -> None:
    text = 'Here is the plan:\n{"original_query":"q","research_intent":"find","core_concepts":[],"methods":[],"datasets":[],"domains":[],"time_constraints":[],"venue_constraints":[],"other_constraints":[],"subqueries":["q"]}\nDone.'
    assert parse_query_plan(text, "q").research_intent == "find"


@pytest.mark.parametrize("text", ["not json", "{}", '{"original_query":"q","research_intent":"i","core_concepts":"bad","methods":[],"datasets":[],"domains":[],"time_constraints":[],"venue_constraints":[],"other_constraints":[],"subqueries":[]}'])
def test_query_plan_rejects_invalid_output(text: str) -> None:
    with pytest.raises(ValueError):
        parse_query_plan(text, "q")


def test_query_plan_rejects_missing_key() -> None:
    with pytest.raises(ValueError, match="schema mismatch"):
        parse_query_plan('{"original_query":"q"}', "q")


def test_query_plan_rejects_truncated_json() -> None:
    with pytest.raises(ValueError, match="no complete JSON object"):
        parse_query_plan('{"original_query":"q","research_intent":"find"', "q")


class _PlannerQwen(QwenAgentPolicy):
    def __init__(self, text: str) -> None:
        self.text = text

    def generate_text(self, messages, *, max_new_tokens=None):
        return TextGeneration(self.text, 10, 20)


def test_query_planner_fallback_has_bounded_diagnostics() -> None:
    result = QueryPlanner().build("complex original", _PlannerQwen('{"truncated":'))
    diagnostics = result.public_diagnostics()
    assert result.plan.subqueries == ["complex original"]
    assert diagnostics["planner_fallback_used"] is True
    assert diagnostics["planner_valid"] is False
    assert diagnostics["planner_raw_output_chars"] == len('{"truncated":')
    assert "raw_output" not in diagnostics


def test_complex_query_schema_validation_preserves_generated_concepts() -> None:
    text = '{"original_query":"complex","research_intent":"find efficiency studies","core_concepts":["LLM search agents","search cost","retrieval efficiency","stopping criteria"],"methods":["reinforcement learning"],"datasets":[],"domains":["academic retrieval"],"time_constraints":[],"venue_constraints":[],"other_constraints":[],"subqueries":["RL LLM search agents","adaptive retrieval stopping criteria"]}'
    result = QueryPlanner().build("complex", _PlannerQwen(text))
    assert result.generated and len(result.plan.subqueries) == 2
    assert result.plan.methods == ["reinforcement learning"]
    assert result.public_diagnostics()["planner_json_extraction"] == "direct"


def test_query_planner_non_qwen_falls_back_without_calling_policy() -> None:
    result = QueryPlanner().build("original", object())
    assert result.plan.subqueries == ["original"] and result.generated is False


def test_fallback_query_plan_preserves_original_query() -> None:
    assert fallback_query_plan(" original ").plan.original_query == "original"


def test_online_reranker_assigns_levels_and_orders() -> None:
    high, low = _candidate("high"), _candidate("low")
    pairs = {("q", "high\nhigh"): 4.0, ("q", "low\nlow"): -4.0}
    ranked = OnlinePaperReranker(DeterministicPairScorer(pairs)).rerank("q", [low, high])
    assert ranked[0].title == "high" and ranked[0].relevance_level == "highly_relevant"
    assert ranked[1].relevance_level == "partially_relevant"


def test_result_organizer_uses_only_candidate_metadata() -> None:
    groups = organize_results([
        {"id": "core", "candidate_type": "paper", "relevance_score": 0.7, "publication_year": 2025, "citation_count": 1},
        {"id": "classic", "candidate_type": "paper", "relevance_score": 0.6, "publication_year": 2000, "citation_count": 500},
        {"id": "web", "candidate_type": "related_resource"},
    ])
    mapped = {group["id"]: group["candidate_ids"] for group in groups}
    assert mapped["core_recommendations"] == ["core", "classic"]
    assert mapped["foundational_work"] == ["classic"]
    assert mapped["related_resources"] == ["web"]


def test_result_organizer_excludes_irrelevant_recent_and_foundational_papers() -> None:
    groups = organize_results([
        {"id": "new-low", "candidate_type": "paper", "relevance_score": 0.01, "publication_year": 2026, "citation_count": 0},
        {"id": "old-low", "candidate_type": "paper", "relevance_score": 0.01, "publication_year": 1990, "citation_count": 10000},
    ], ResultOrganizerConfig(minimum_relevance_score=0.45))
    assert groups == []


def test_query_plan_can_contain_multiple_subqueries() -> None:
    text = '{"original_query":"q","research_intent":"find","core_concepts":[],"methods":[],"datasets":[],"domains":[],"time_constraints":[],"venue_constraints":[],"other_constraints":[],"subqueries":["q1","q2","q3"]}'
    assert len(parse_query_plan(text, "q").subqueries) == 3


def test_doi_dedup_across_distinct_titles() -> None:
    first, second = _work("W1", "Title A"), _work("W2", "Title B")
    client = _openalex(lambda request: httpx.Response(200, json={"results": [first, second]}, request=request))
    assert len(AcademicSearch(openalex_client=client).search("q")) == 1


def test_title_fallback_dedup_across_distinct_urls() -> None:
    payload = {"organic": [
        {"title": "Same Paper", "link": "https://arxiv.org/a"},
        {"title": "Same Paper", "link": "https://example.edu/b"},
    ]}
    serper = SerperClient("secret", client=httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload, request=request))), network_retries=0)
    assert len(AcademicSearch(serper).search("q")) == 1


def test_online_prompt_contains_plan_and_no_ground_truth_terms() -> None:
    state = AgentState("t", "q", "q", metadata={"query_plan": {"subqueries": ["q1"]}})
    prompt = serialize_online_agent_prompt(state, [], None).lower()
    assert "structured query plan" in prompt and "q1" in prompt
    assert all(secret not in prompt + ONLINE_SYSTEM_PROMPT.lower() for secret in ("qrels", "relevant_paper_ids", "recall@", "mrr"))


def test_citation_expansion_deduplicates_existing_paper() -> None:
    calls = 0
    def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"results": [_work()]}, request=request)
    env = OnlineLiteratureEnvironment(AcademicSearch(openalex_client=_openalex(handler)))
    env.reset("q")
    env.step(AgentAction(ActionType.KEYWORD_SEARCH, query="q"))
    _, observation, _, _, _ = env.step(AgentAction(ActionType.EXPAND_CITATION, paper_id="openalex-W1", direction=CitationDirection.CITATIONS))
    assert observation.candidates_added == 0 and len(env.final_candidates()) == 1


class _TokenPolicy(AgentPolicy):
    def __init__(self) -> None:
        self.actions = [
            ActionDecision(AgentAction(ActionType.KEYWORD_SEARCH, query="q"), "search", True, input_tokens=3, output_tokens=2),
            ActionDecision(AgentAction(ActionType.STOP), "stop", True, input_tokens=4, output_tokens=3),
        ]

    def generate_action(self, state, messages):
        return self.actions.pop(0)


def test_runner_sums_exact_policy_token_counts() -> None:
    payload = {"organic": []}
    serper = SerperClient("secret", client=httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload, request=request))), network_retries=0)
    result = OnlineInferenceRunner(OnlineLiteratureEnvironment(AcademicSearch(serper)), _TokenPolicy()).run_query("q")
    assert result.metrics["input_tokens"] == 7
    assert result.metrics["output_tokens"] == 5
    assert result.metrics["total_tokens"] == 12
    for key in (
        "query_plan_latency_ms", "policy_generation_latency_ms", "openalex_latency_ms",
        "serper_latency_ms", "rerank_latency_ms", "organizer_latency_ms", "total_latency_ms",
    ):
        assert isinstance(result.cost_metrics[key], float)
        assert result.cost_metrics[key] >= 0

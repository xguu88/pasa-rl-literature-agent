"""Offline tests for Serper parsing, errors, ranking, and safe URLs."""

import httpx
import pytest

from src.retrieval.online.academic_search import AcademicSearch, classify_candidate
from src.retrieval.online.models import OnlinePaperCandidate
from src.retrieval.online.models import canonicalize_http_url
from src.retrieval.online.serper_client import (
    SerperAuthenticationError,
    SerperClient,
    SerperConfigurationError,
    SerperRateLimitError,
    SerperResponseError,
    SerperServiceError,
)


def _client(handler, **kwargs) -> SerperClient:
    return SerperClient(
        "test-secret",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        network_retries=kwargs.pop("network_retries", 0),
        **kwargs,
    )


def test_serper_json_parsing_and_official_request_shape() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://google.serper.dev/search"
        assert request.method == "POST"
        assert request.headers["X-API-KEY"] == "test-secret"
        assert request.read() == b'{"q":"graph retrieval","num":5}'
        return httpx.Response(
            200,
            json={"organic": [{"title": "Paper", "link": "https://arxiv.org/abs/1", "snippet": "A preprint", "position": 1}]},
        )

    candidates = AcademicSearch(_client(handler)).search("graph retrieval", top_k=5)
    assert len(candidates) == 1
    assert candidates[0].snippet == "A preprint"
    assert candidates[0].published_date is None


def test_academic_results_rank_above_non_academic_without_hard_filtering() -> None:
    payload = {
        "organic": [
            {"title": "Marketing blog", "link": "https://medium.com/post", "snippet": "blog", "position": 1},
            {"title": "Research preprint", "link": "https://arxiv.org/abs/2", "snippet": "paper", "position": 2},
            {"title": "University paper", "link": "https://lab.example.edu/paper.pdf", "snippet": "conference paper", "position": 3},
        ]
    }
    search = AcademicSearch(_client(lambda _: httpx.Response(200, json=payload)))
    results = search.search("retrieval")
    assert [item.domain for item in results[:2]] == ["arxiv.org", "lab.example.edu"]
    assert any(item.domain == "medium.com" for item in results)


@pytest.mark.parametrize(
    ("domain", "expected"),
    [
        ("arxiv.org", "paper"),
        ("openreview.net", "paper"),
        ("nature.com", "paper"),
        ("proceedings.mlr.press", "paper"),
        ("github.com", "related_resource"),
        ("medium.com", "related_resource"),
        ("marktechpost.com", "related_resource"),
        ("unknown.example", "related_resource"),
    ],
)
def test_candidate_classification(domain: str, expected: str) -> None:
    candidate = OnlinePaperCandidate(
        id="candidate",
        title="Relevant result",
        url=f"https://{domain}/result",
        snippet="paper and tutorial material",
        source=domain,
        domain=domain,
        rank=1,
        query_used="query",
        search_rank=1,
        academic_score=999,
    )
    assert classify_candidate(candidate) == expected


@pytest.mark.parametrize("url", ["javascript:alert(1)", "data:text/plain,x", "file:///x", ""])
def test_unsafe_urls_are_rejected(url: str) -> None:
    assert canonicalize_http_url(url) is None


def test_url_canonicalization_removes_tracking_for_dedup() -> None:
    left = canonicalize_http_url("https://ARXIV.org/abs/1/?utm_source=x#part")
    right = canonicalize_http_url("https://arxiv.org/abs/1")
    assert left == right == "https://arxiv.org/abs/1"


def test_missing_serper_key() -> None:
    with pytest.raises(SerperConfigurationError, match="SERPER_API_KEY is required"):
        SerperClient("")


def test_timeout_retries_once_then_fails() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timeout", request=request)

    with pytest.raises(SerperServiceError, match="network request failed"):
        _client(handler, network_retries=1).search("query")
    assert calls == 2


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (401, SerperAuthenticationError),
        (403, SerperAuthenticationError),
        (429, SerperRateLimitError),
        (500, SerperServiceError),
    ],
)
def test_http_errors_are_safe(status: int, error: type[Exception]) -> None:
    with pytest.raises(error):
        _client(lambda _: httpx.Response(status, text="secret response body")).search("query")


def test_malformed_json() -> None:
    with pytest.raises(SerperResponseError, match="malformed JSON"):
        _client(lambda _: httpx.Response(200, text="not json")).search("query")

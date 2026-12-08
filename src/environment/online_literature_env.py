"""Ground-truth-free online environment backed by academic search APIs."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from time import perf_counter
from uuid import uuid4

from src.agent.actions import ActionType, AgentAction
from src.agent.state import AgentState
from src.agent.validator import validate_action
from src.retrieval.online.academic_search import AcademicSearch
from src.retrieval.online.models import OnlinePaperCandidate
from src.retrieval.online.paper_reranker import OnlinePaperReranker


@dataclass(slots=True)
class OnlineObservation:
    action_type: str | None
    query_used: str | None = None
    results: list[dict[str, object]] = field(default_factory=list)
    results_count: int = 0
    candidates_added: int = 0
    message: str = ""
    remaining_budget: dict[str, int] = field(default_factory=dict)
    terminated: bool = False
    valid_action: bool = True
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class OnlineLiteratureEnvironment:
    """KeywordSearch means Serper here; no benchmark task or reward calculator exists."""

    def __init__(
        self,
        search_backend: AcademicSearch,
        *,
        max_steps: int = 4,
        max_searches: int = 3,
        search_top_k: int = 10,
        final_top_k: int = 20,
        reranker: OnlinePaperReranker | None = None,
    ) -> None:
        if max_steps <= 0 or max_searches <= 0:
            raise ValueError("online step/search budgets must be positive")
        self.search_backend = search_backend
        self.max_steps = max_steps
        self.max_searches = min(max_searches, 3)
        self.search_top_k = search_top_k
        self.final_top_k = final_top_k
        self.reranker = reranker
        self.state: AgentState | None = None
        self.candidate_memory: dict[str, OnlinePaperCandidate] = {}
        self.duplicate_query_count = 0
        self._ranked_cache: list[OnlinePaperCandidate] = []
        self._candidates_dirty = True
        self.rerank_latency_ms = 0.0

    @property
    def serper_requests(self) -> int:
        return self.search_backend.request_counts["serper"]

    @property
    def openalex_requests(self) -> int:
        return self.search_backend.request_counts["openalex"]

    @property
    def citation_requests(self) -> int:
        return self.search_backend.request_counts["citation"]

    @property
    def openalex_latency_ms(self) -> float:
        return self.search_backend.latency_breakdown["openalex_latency_ms"]

    @property
    def serper_latency_ms(self) -> float:
        return self.search_backend.latency_breakdown["serper_latency_ms"]

    def _budget(self) -> dict[str, int]:
        assert self.state is not None
        return {
            "steps": max(0, self.max_steps - self.state.step),
            "searches": max(0, self.max_searches - self.state.search_count),
        }

    def reset(self, query: str) -> tuple[AgentState, OnlineObservation]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be non-empty")
        normalized = query.strip()
        self.state = AgentState(
            task_id=f"online-{uuid4().hex}",
            original_query=normalized,
            current_query=normalized,
            max_steps=self.max_steps,
            remaining_budget=float(self.max_steps),
            seen_queries=[],
            metadata={
                "max_searches": self.max_searches,
                "max_serper_requests": (
                    self.search_backend.client.max_requests if self.search_backend.client else 0
                ),
                "max_openalex_requests": (
                    self.search_backend.openalex_client.max_requests
                    if self.search_backend.openalex_client else 0
                ),
                "academic_backends": {
                    "openalex": self.search_backend.openalex_client is not None,
                    "serper": self.search_backend.client is not None,
                },
            },
        )
        self.candidate_memory = {}
        self.duplicate_query_count = 0
        self._ranked_cache = []
        self._candidates_dirty = True
        self.rerank_latency_ms = 0.0
        if self.search_backend.client:
            self.search_backend.client.request_count = 0
            self.search_backend.client.latency_ms = 0.0
        if self.search_backend.openalex_client:
            self.search_backend.openalex_client.request_count = 0
            self.search_backend.openalex_client.citation_request_count = 0
            self.search_backend.openalex_client.latency_ms = 0.0
        return deepcopy(self.state), OnlineObservation(
            action_type=None, message="online environment reset", remaining_budget=self._budget()
        )

    def abort_invalid_model_output(self) -> tuple[AgentState, OnlineObservation, bool]:
        if self.state is None:
            raise RuntimeError("reset(query) must be called first")
        self.state.step += 1
        self.state.terminated = True
        self.state.termination_reason = "invalid_model_output"
        observation = OnlineObservation(
            action_type=None,
            message="Model output invalid",
            remaining_budget=self._budget(),
            terminated=True,
            valid_action=False,
            error="model_output_invalid",
        )
        return deepcopy(self.state), observation, True

    def step(
        self, action: AgentAction
    ) -> tuple[AgentState, OnlineObservation, float, bool, dict[str, object]]:
        if self.state is None:
            raise RuntimeError("reset(query) must be called first")
        if self.state.terminated:
            observation = OnlineObservation(
                action_type=action.action.value,
                message="online environment already terminated",
                remaining_budget=self._budget(),
                terminated=True,
                valid_action=False,
            )
            return deepcopy(self.state), observation, 0.0, True, {}

        self.state.step += 1
        self.state.remaining_budget = float(max(0, self.max_steps - self.state.step))
        self.state.action_history.append(deepcopy(action))
        try:
            validate_action(action)
            if action.action not in {
                ActionType.KEYWORD_SEARCH, ActionType.EXPAND_CITATION, ActionType.STOP
            }:
                raise ValueError(f"online capability disabled: {action.action.value}")
            observation = (
                self._search(action) if action.action is ActionType.KEYWORD_SEARCH
                else self._expand_citation(action) if action.action is ActionType.EXPAND_CITATION
                else self._stop()
            )
        except (TypeError, ValueError) as exc:
            observation = OnlineObservation(
                action_type=action.action.value,
                message=f"invalid online action: {exc}",
                valid_action=False,
            )

        if not self.state.terminated and self.state.step >= self.max_steps:
            self.state.terminated = True
            self.state.termination_reason = "max_steps"
            observation.terminated = True
            observation.message = f"{observation.message}; max_steps reached"
        observation.remaining_budget = self._budget()
        return deepcopy(self.state), observation, 0.0, self.state.terminated, {
            "reward_kind": "operational_neutral",
            "benchmark_reward": None,
        }

    def _search(self, action: AgentAction) -> OnlineObservation:
        assert self.state is not None and action.query is not None
        if self.state.search_count >= self.max_searches:
            self.state.terminated = True
            self.state.termination_reason = "max_searches"
            return OnlineObservation(
                action_type=action.action.value,
                query_used=action.query,
                message="search budget exhausted",
                terminated=True,
                valid_action=False,
                error="search_budget_exhausted",
            )
        self.state.search_count += 1
        query = action.query.strip()
        duplicate_query = query in self.state.seen_queries
        if duplicate_query:
            self.duplicate_query_count += 1
        else:
            self.state.seen_queries.append(query)
        self.state.current_query = query
        try:
            results = self.search_backend.search(
                query, top_k=min(action.top_k or self.search_top_k, 20)
            )
        except RuntimeError as exc:
            return OnlineObservation(
                action_type=action.action.value,
                query_used=query,
                message=str(exc),
                valid_action=True,
                error=exc.__class__.__name__,
            )
        added = 0
        for candidate in results:
            key = candidate.dedup_key()
            existing = self.candidate_memory.get(key)
            if existing is None:
                candidate.first_seen_step = self.state.step
                self.candidate_memory[key] = candidate
                added += 1
                continue
            if query not in existing.queries_seen_in:
                existing.queries_seen_in.append(query)
            existing.best_rank = min(existing.best_rank, candidate.rank)
            existing.search_rank = min(existing.search_rank, candidate.search_rank)
            existing.rank = existing.search_rank
            existing.academic_score = max(existing.academic_score, candidate.academic_score)
            existing.external_ids.update(candidate.external_ids)
            if not existing.abstract and candidate.abstract:
                existing.abstract = candidate.abstract
            if not existing.authors and candidate.authors:
                existing.authors = list(candidate.authors)
            for field_name in ("publication_year", "venue", "citation_count", "cited_by_count"):
                if getattr(existing, field_name) is None:
                    setattr(existing, field_name, getattr(candidate, field_name))
        self._candidates_dirty = True
        ranked = self.final_candidates()
        self.state.retrieved_paper_ids = [item.id for item in ranked]
        self.state.candidate_paper_ids = list(self.state.retrieved_paper_ids)
        return OnlineObservation(
            action_type=action.action.value,
            query_used=query,
            results=[item.to_dict() for item in results],
            results_count=len(results),
            candidates_added=added,
            message=(
                "Serper search complete" if self.search_backend.openalex_client is None
                else "Academic search complete"
            ),
        )

    def _expand_citation(self, action: AgentAction) -> OnlineObservation:
        assert self.state is not None and action.paper_id is not None and action.direction is not None
        source = next((item for item in self.candidate_memory.values() if item.id == action.paper_id), None)
        openalex_id = source.external_ids.get("openalex_id") if source else None
        if not openalex_id:
            return OnlineObservation(
                action_type=action.action.value,
                message="selected paper has no OpenAlex citation identifier",
                valid_action=False,
                error="citation_source_unavailable",
            )
        try:
            results = self.search_backend.expand_citations(
                openalex_id, action.direction.value, top_k=self.search_top_k
            )
        except RuntimeError as exc:
            return OnlineObservation(
                action_type=action.action.value, message=str(exc), valid_action=True,
                error=exc.__class__.__name__,
            )
        added = 0
        for candidate in results:
            key = candidate.dedup_key()
            if key not in self.candidate_memory:
                candidate.first_seen_step = self.state.step
                self.candidate_memory[key] = candidate
                added += 1
        self._candidates_dirty = True
        return OnlineObservation(
            action_type=action.action.value,
            results=[item.to_dict() for item in results],
            results_count=len(results), candidates_added=added,
            message=f"OpenAlex {action.direction.value} expansion complete",
        )

    def _stop(self) -> OnlineObservation:
        assert self.state is not None
        self.state.selected_paper_ids = [item.id for item in self.final_candidates()]
        self.state.terminated = True
        self.state.termination_reason = "stop"
        return OnlineObservation(
            action_type=ActionType.STOP.value,
            message="agent stopped",
            terminated=True,
        )

    def final_candidates(self) -> list[OnlinePaperCandidate]:
        if not self._candidates_dirty:
            return self._ranked_cache[: self.final_top_k]
        candidates = list(self.candidate_memory.values())
        if self.reranker is not None and self.state is not None:
            started = perf_counter()
            try:
                ranked = self.reranker.rerank(self.state.original_query, candidates)
            finally:
                self.rerank_latency_ms += (perf_counter() - started) * 1000
        else:
            ranked = sorted(
                candidates,
                key=lambda item: (-item.academic_score, item.search_rank, item.first_seen_step, item.title.lower()),
            )
        ranked = ranked[: self.final_top_k]
        for recommended_rank, candidate in enumerate(ranked, start=1):
            candidate.recommended_rank = recommended_rank
        self._ranked_cache = ranked
        self._candidates_dirty = False
        return self._ranked_cache

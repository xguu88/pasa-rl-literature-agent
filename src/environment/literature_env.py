"""实现与 Qwen、SFT、PPO 完全解耦的文献检索交互环境。"""

from copy import deepcopy
from typing import Any

from src.agent.actions import ActionType, AgentAction
from src.agent.state import AgentState
from src.agent.trajectory import AgentTrajectory, TrajectoryStep
from src.agent.validator import validate_action
from src.environment.capabilities import EnvironmentCapabilities
from src.environment.config import EnvironmentConfig
from src.environment.observation import EnvironmentObservation
from src.environment.reward_calculator import RewardCalculator
from src.evaluation.tasks import RetrievalTask
from src.retrieval.base import Retriever
from src.retrieval.citation_graph import CitationGraph
from src.retrieval.corpus import PaperCorpus
from src.retrieval.reranker import Reranker
from src.retrieval.types import RetrievalResult, RetrievalSource


class LiteratureEnvironment:
    """执行结构化 Action，维护最近一次候选排名并产生增量奖励轨迹。
执行 Action
↓
调用对应 Retriever / Tool
↓
更新候选论文、历史、预算等 State
↓
计算检索指标 / 成功情况
↓
根据 RewardCalculator 计算 reward
↓
返回 next_state, observation, reward, done

    """

    def __init__(
        self,
        corpus: PaperCorpus,
        bm25_retriever: Retriever,
        dense_retriever: Retriever,
        *,
        hybrid_retriever: Retriever | None = None,
        reranker: Reranker | None = None,
        citation_graph: CitationGraph | None = None,
        reward_calculator: RewardCalculator | None = None,
        config: EnvironmentConfig | None = None,
        capabilities: EnvironmentCapabilities | None = None,
    ) -> None:
        """注入 Retrieval 能力；SciFact 默认禁用 Rerank 和 ExpandCitation。"""

        if not isinstance(corpus, PaperCorpus):
            raise TypeError("corpus 必须是 PaperCorpus")
        if not isinstance(bm25_retriever, Retriever) or not isinstance(dense_retriever, Retriever):
            raise TypeError("BM25 和 Dense 必须实现 Retriever")
        self.corpus = corpus
        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.citation_graph = citation_graph
        self.config = config or EnvironmentConfig()
        self.config.validate()
        self.capabilities = capabilities or EnvironmentCapabilities.scifact()
        self.reward_calculator = reward_calculator or RewardCalculator(self.config)
        self._task: RetrievalTask | None = None
        self._state: AgentState | None = None
        self._candidate_results: list[RetrievalResult] = []
        self._search_keys: set[tuple[ActionType, str]] = set()
        self.trajectory: AgentTrajectory | None = None

    def _budget(self) -> dict[str, int]:
        """返回 Agent 可见的剩余步骤、搜索和阅读次数。"""

        assert self._state is not None
        return {
            "steps": max(0, self.config.max_steps - self._state.step),
            "searches": max(0, self.config.max_searches - self._state.search_count),
            "reads": max(0, self.config.max_reads - self._state.read_count),
        }

    def reset(
        self,
        task: RetrievalTask,
    ) -> tuple[AgentState, EnvironmentObservation]:
        """重置单任务状态；ground truth 仅保留在 Environment 私有 task 中。"""

        if not isinstance(task, RetrievalTask):
            raise TypeError("task 必须是 RetrievalTask")
        self._task = task
        self._state = AgentState(
            task_id=task.task_id,
            original_query=task.question,
            current_query=task.question,
            max_steps=self.config.max_steps,
            remaining_budget=float(self.config.max_steps),
            seen_queries=[task.question],
        )
        self._candidate_results = []
        self._search_keys = set()
        self.trajectory = AgentTrajectory(task_id=task.task_id, total_reward=0.0, success=False)
        observation = EnvironmentObservation(
            action_type=None,
            message="environment reset",
            remaining_budget=self._budget(),
        )
        return deepcopy(self._state), observation

    def _set_candidates(self, results: list[RetrievalResult]) -> list[str]:
        """采用最近一次 retrieval ranking，并按 paper_id 稳定去重。"""

        assert self._state is not None
        unique: list[RetrievalResult] = []
        seen: set[str] = set()
        for result in results:
            if result.paper_id not in seen:
                seen.add(result.paper_id)
                unique.append(result)
        previously_retrieved = set(self._state.retrieved_paper_ids)
        new_ids = [item.paper_id for item in unique if item.paper_id not in previously_retrieved]
        for paper_id in new_ids:
            self._state.retrieved_paper_ids.append(paper_id)
        self._candidate_results = unique
        self._state.candidate_paper_ids = [item.paper_id for item in unique]
        return new_ids

    def _invalid_observation(
        self,
        action: AgentAction,
        message: str,
        *,
        budget_exceeded: bool = False,
    ) -> EnvironmentObservation:
        """构造不抛异常的无效动作观察。"""

        return EnvironmentObservation(
            action_type=action.action,
            message=message,
            remaining_budget=self._budget(),
            valid_action=False,
            events={"budget_exceeded": budget_exceeded},
        )

    def step(
        self,
        action: AgentAction,
    ) -> tuple[AgentState, EnvironmentObservation, float, bool, dict[str, Any]]:
        """执行一次动作；无效动作消耗 step、返回负奖励且不使进程崩溃。"""

        if self._state is None or self._task is None or self.trajectory is None:
            raise RuntimeError("必须先调用 reset(task)")
        if self._state.terminated:
            observation = self._invalid_observation(action, "environment already terminated")
            return deepcopy(self._state), observation, 0.0, True, {"success": self.trajectory.success}

        state_before = deepcopy(self._state)
        self._state.step += 1
        self._state.remaining_budget = float(max(0, self.config.max_steps - self._state.step))
        self._state.action_history.append(deepcopy(action))
        observation: EnvironmentObservation
        try:
            validate_action(action)
            if not self.capabilities.supports(action.action):
                observation = self._invalid_observation(
                    action, f"capability disabled: {action.action.value}"
                )
            else:
                observation = self._execute_valid_action(action)
        except (TypeError, ValueError, KeyError) as exc:
            observation = self._invalid_observation(action, f"invalid action: {exc}")

        if not self._state.terminated and self._state.step >= self.config.max_steps:
            self._state.terminated = True
            self._state.termination_reason = "max_steps"
            observation.terminated = True
            observation.events["budget_exceeded"] = True
            observation.message = f"{observation.message}; max_steps reached"
        observation.remaining_budget = self._budget()
        reward_components = self.reward_calculator.calculate(
            self._task, state_before, action, observation, self._state
        )
        state_after = deepcopy(self._state)
        step_record = TrajectoryStep(
            step=self._state.step,
            state_before=state_before,
            action=deepcopy(action),
            observation=observation.to_dict(),
            state_after=state_after,
            reward=reward_components.total,
            reward_components=reward_components.to_dict(),
        )
        self.trajectory.steps.append(step_record)
        self.trajectory.total_reward = float(
            (self.trajectory.total_reward or 0.0) + reward_components.total
        )
        done = self._state.terminated
        return state_after, observation, reward_components.total, done, {
            "reward_components": reward_components.to_dict(),
            "success": bool(self.trajectory.success),
        }

    def _execute_valid_action(self, action: AgentAction) -> EnvironmentObservation:
        """分派已经通过协议和 capability 校验的动作。"""

        assert self._state is not None and self._task is not None
        if action.action is ActionType.REWRITE_QUERY:
            assert action.query is not None
            duplicate = action.query in self._state.seen_queries
            self._state.current_query = action.query
            if not duplicate:
                self._state.seen_queries.append(action.query)
            return EnvironmentObservation(
                action_type=action.action,
                query_used=action.query,
                message="query rewritten",
                events={"duplicate_query": duplicate},
            )
        if action.action in {
            ActionType.KEYWORD_SEARCH,
            ActionType.SEMANTIC_SEARCH,
            ActionType.HYBRID_SEARCH,
        }:
            return self._execute_search(action)
        if action.action is ActionType.READ_PAPER:
            return self._execute_read(action)
        if action.action is ActionType.RERANK:
            return self._execute_rerank(action)
        if action.action is ActionType.EXPAND_CITATION:
            return self._execute_expand(action)
        if action.action is ActionType.STOP:
            if action.candidate_ids and not set(action.candidate_ids) <= set(
                self._state.candidate_paper_ids
            ):
                raise ValueError("Stop candidate_ids 必须来自当前候选池")
            selected = list(action.candidate_ids) or self._state.candidate_paper_ids[
                : self.config.stop_success_k
            ]
            self._state.selected_paper_ids = selected
            relevant = set(self._task.relevant_paper_ids)
            success = bool(set(selected) & relevant)
            self._state.terminated = True
            self._state.termination_reason = "stop"
            assert self.trajectory is not None
            self.trajectory.success = success
            return EnvironmentObservation(
                action_type=action.action,
                message="successful stop" if success else "failed stop",
                terminated=True,
                events={"success": success},
            )
        raise ValueError(f"unsupported action: {action.action.value}")

    def _execute_search(self, action: AgentAction) -> EnvironmentObservation:
        """执行 BM25 或 Dense，并用最近一次排名替换候选记忆。"""

        assert self._state is not None
        if self._state.search_count >= self.config.max_searches:
            self._state.terminated = True
            self._state.termination_reason = "max_searches"
            return self._invalid_observation(
                action, "search budget exceeded", budget_exceeded=True
            )
        query = action.query or self._state.current_query
        top_k = action.top_k or self.config.search_top_k
        if action.action is ActionType.KEYWORD_SEARCH:
            retriever = self.bm25_retriever
        elif action.action is ActionType.SEMANTIC_SEARCH:
            retriever = self.dense_retriever
        else:
            if self.hybrid_retriever is None:
                raise ValueError("HybridSearch capability 已启用，但 HybridRetriever 未配置")
            retriever = self.hybrid_retriever
        results = retriever.retrieve(query, top_k)
        key = (action.action, query)
        duplicate = key in self._search_keys
        self._search_keys.add(key)
        if query not in self._state.seen_queries:
            self._state.seen_queries.append(query)
        self._state.search_count += 1
        new_ids = self._set_candidates(results)
        return EnvironmentObservation(
            action_type=action.action,
            query_used=query,
            retrieved_results=deepcopy(self._candidate_results),
            new_paper_ids=new_ids,
            message="retrieval complete",
            events={"duplicate_query": duplicate},
        )

    def _execute_read(self, action: AgentAction) -> EnvironmentObservation:
        """返回论文标题与摘要；重复阅读只产生惩罚，不重复写入 memory。"""

        assert self._state is not None and action.paper_id is not None
        if self._state.read_count >= self.config.max_reads:
            self._state.terminated = True
            self._state.termination_reason = "max_reads"
            return self._invalid_observation(action, "read budget exceeded", budget_exceeded=True)
        paper = self.corpus.require(action.paper_id)
        duplicate = action.paper_id in self._state.read_paper_ids
        if not duplicate:
            self._state.read_paper_ids.append(action.paper_id)
        self._state.read_count += 1
        return EnvironmentObservation(
            action_type=action.action,
            read_paper={
                "paper_id": paper.paper_id,
                "title": paper.title,
                "abstract": paper.abstract or "",
            },
            message="paper read",
            events={"duplicate_read": duplicate},
        )

    def _execute_rerank(self, action: AgentAction) -> EnvironmentObservation:
        """在 capability 和真实 Reranker 均存在时重排当前候选。"""

        if self.reranker is None:
            raise ValueError("reranker 未配置")
        requested = set(action.candidate_ids)
        candidates = [item for item in self._candidate_results if item.paper_id in requested]
        if len(candidates) != len(requested):
            raise ValueError("Rerank candidate_ids 必须来自当前候选池")
        reranked = self.reranker.rerank(
            self._state.current_query, candidates, action.top_k or len(candidates)  # type: ignore[union-attr]
        )
        new_ids = self._set_candidates(reranked)
        return EnvironmentObservation(
            action_type=action.action,
            query_used=self._state.current_query,  # type: ignore[union-attr]
            retrieved_results=deepcopy(reranked),
            new_paper_ids=new_ids,
            message="rerank complete",
        )

    def _execute_expand(self, action: AgentAction) -> EnvironmentObservation:
        """只在真实 CitationGraph 存在时展开一跳，不生成虚构边。"""

        if self.citation_graph is None:
            raise ValueError("citation graph 未配置")
        assert action.paper_id is not None and action.direction is not None
        neighbor_ids = self.citation_graph.expand(
            action.paper_id, action.direction, action.top_k or self.config.search_top_k
        )
        results: list[RetrievalResult] = []
        for paper_id in neighbor_ids:
            paper = self.corpus.get(paper_id)
            if paper is not None:
                results.append(
                    RetrievalResult(
                        paper_id=paper.paper_id,
                        title=paper.title,
                        rank=len(results) + 1,
                        source=RetrievalSource.CITATION,
                    )
                )
        new_ids = self._set_candidates(results)
        return EnvironmentObservation(
            action_type=action.action,
            retrieved_results=deepcopy(results),
            new_paper_ids=new_ids,
            message="citation expansion complete",
        )

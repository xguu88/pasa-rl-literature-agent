"""根据内部 task truth 计算单步增量奖励，不把标签写入可见状态。"""

from src.agent.actions import ActionType, AgentAction
from src.agent.state import AgentState
from src.environment.config import EnvironmentConfig
from src.environment.observation import EnvironmentObservation
from src.environment.reward import RewardComponents
from src.evaluation.metrics import mrr, recall_at_k
from src.evaluation.tasks import RetrievalTask


class RewardCalculator:
    """将质量增量、停止成功信号和动作成本拆成可解释分量。"""

    def __init__(self, config: EnvironmentConfig) -> None:
        """绑定环境奖励配置，不持有 Retriever 或 Agent。"""

        if not isinstance(config, EnvironmentConfig):
            raise TypeError("config 必须是 EnvironmentConfig")
        self.config = config

    def calculate(
        self,
        task: RetrievalTask,
        state_before: AgentState,
        action: AgentAction,
        observation: EnvironmentObservation,
        state_after: AgentState,
    ) -> RewardComponents:
        """只奖励本动作带来的 Recall/MRR 增量，并加入成本与事件惩罚。"""

        relevant = set(task.relevant_paper_ids)
        before_ids = state_before.candidate_paper_ids
        after_ids = state_after.candidate_paper_ids
        before_recall = recall_at_k(before_ids, relevant, max(1, len(before_ids)))
        after_recall = recall_at_k(after_ids, relevant, max(1, len(after_ids)))
        before_mrr = mrr(before_ids, relevant)
        after_mrr = mrr(after_ids, relevant)
        newly_relevant = len(set(observation.new_paper_ids) & relevant)
        # 首次命中奖励依据累计 retrieved memory，避免论文离开再回到最近候选时重复领取。
        had_hit = bool(set(state_before.retrieved_paper_ids) & relevant)
        has_hit = bool(set(state_after.retrieved_paper_ids) & relevant)

        components = RewardComponents(
            delta_recall=(after_recall - before_recall) * self.config.delta_recall_weight,
            delta_mrr=(after_mrr - before_mrr) * self.config.delta_mrr_weight,
            new_relevant=newly_relevant * self.config.new_relevant_reward,
            first_hit_bonus=(self.config.first_hit_bonus if has_hit and not had_hit else 0.0),
            success_stop_bonus=(
                self.config.success_stop_bonus
                if action.action is ActionType.STOP and observation.events.get("success", False)
                else 0.0
            ),
            step_cost=self.config.step_cost,
            keyword_search_cost=(
                self.config.action_costs.get(ActionType.KEYWORD_SEARCH.value, 0.0)
                if action.action is ActionType.KEYWORD_SEARCH
                else 0.0
            ),
            semantic_search_cost=(
                self.config.action_costs.get(ActionType.SEMANTIC_SEARCH.value, 0.0)
                if action.action is ActionType.SEMANTIC_SEARCH
                else 0.0
            ),
            hybrid_search_cost=(
                self.config.action_costs.get(ActionType.HYBRID_SEARCH.value, 0.0)
                if action.action is ActionType.HYBRID_SEARCH
                else 0.0
            ),
            rewrite_cost=(
                self.config.action_costs.get(ActionType.REWRITE_QUERY.value, 0.0)
                if action.action is ActionType.REWRITE_QUERY
                else 0.0
            ),
            rerank_cost=(
                self.config.action_costs.get(ActionType.RERANK.value, 0.0)
                if action.action is ActionType.RERANK
                else 0.0
            ),
            expand_citation_cost=(
                self.config.action_costs.get(ActionType.EXPAND_CITATION.value, 0.0)
                if action.action is ActionType.EXPAND_CITATION
                else 0.0
            ),
            read_cost=(
                self.config.action_costs.get(ActionType.READ_PAPER.value, 0.0)
                if action.action is ActionType.READ_PAPER
                else 0.0
            ),
            stop_cost=(
                self.config.action_costs.get(ActionType.STOP.value, 0.0)
                if action.action is ActionType.STOP
                else 0.0
            ),
            duplicate_query_penalty=(
                self.config.duplicate_query_penalty
                if observation.events.get("duplicate_query", False)
                else 0.0
            ),
            duplicate_read_penalty=(
                self.config.duplicate_read_penalty
                if observation.events.get("duplicate_read", False)
                else 0.0
            ),
            invalid_action_penalty=(
                self.config.invalid_action_penalty if not observation.valid_action else 0.0
            ),
            budget_penalty=(
                self.config.budget_penalty
                if observation.events.get("budget_exceeded", False)
                else 0.0
            ),
        )
        return components.finalize()

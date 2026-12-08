"""测试五策略搜索、字典序选择、alternative 和 all-failed 处理。"""

from src.agent.expert_planner import ExpertPlanner, ExpertPlannerConfig
from src.environment.literature_env import LiteratureEnvironment
from src.evaluation.tasks import RetrievalTask


def test_expert_planner_selects_success_before_cost(
    fixture_environment: LiteratureEnvironment,
) -> None:
    """命中轨迹优先，primary 有明确 score，alternative 动作序列不同且最多一条。"""

    task = RetrievalTask("bm25", "BM25 lexical keyword document ranking", ["p-bm25"])
    plan = ExpertPlanner(
        fixture_environment,
        ExpertPlannerConfig(max_alternative_trajectories=1),
    ).plan(task)
    assert not plan.needs_rewrite and plan.primary is not None
    assert plan.primary.score.success
    assert len(plan.alternatives) <= 1
    assert set(plan.attempted_scores) == {
        "KeywordOnly",
        "SemanticOnly",
        "HybridOnly",
        "KeywordThenSemantic",
        "SemanticThenKeyword",
    }


def test_all_failed_is_marked_needs_rewrite_without_positive(
    fixture_environment: LiteratureEnvironment,
) -> None:
    """全部策略失败时不能随便指定 expert，也不生成伪造 RewriteQuery。"""

    task = RetrievalTask("hard", "completely unrelated query", ["missing-paper"])
    plan = ExpertPlanner(fixture_environment).plan(task)
    assert plan.needs_rewrite and plan.primary is None and not plan.alternatives


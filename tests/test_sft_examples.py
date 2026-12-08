"""测试 trajectory 展开、严格 JSON target 和 metadata/messages 隔离。"""

from src.agent.expert_planner import ExpertPlanner
from src.agent.parser import parse_action
from src.environment.capabilities import EnvironmentCapabilities
from src.environment.literature_env import LiteratureEnvironment
from src.evaluation.tasks import RetrievalTask
from src.retrieval.corpus import PaperCorpus
from src.training.sft_examples import trajectory_to_sft_examples


def test_trajectory_expands_one_sample_per_action(
    fixture_environment: LiteratureEnvironment,
    fixture_corpus: PaperCorpus,
) -> None:
    """每个 transition 生成一条 chat sample，assistant 仅含合法 JSON Action。"""

    task = RetrievalTask("bm25", "BM25 lexical keyword document ranking", ["p-bm25"])
    plan = ExpertPlanner(fixture_environment).plan(task)
    assert plan.primary is not None
    examples = trajectory_to_sft_examples(
        plan.primary, fixture_corpus, EnvironmentCapabilities.scifact()
    )
    assert len(examples) == len(plan.primary.trajectory.steps)
    for example in examples:
        roles = [message["role"] for message in example.messages]
        assert roles == ["system", "user", "assistant"]
        target = example.messages[-1]["content"]
        parse_action(target)
        assert not target.startswith("```") and "reasoning" not in target.lower()
        visible = "\n".join(message["content"] for message in example.messages)
        assert "trajectory_reward" not in visible and "reward_components" not in visible


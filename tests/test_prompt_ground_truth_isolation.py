"""测试 serializer 不接受或输出 internal task truth。"""

from src.agent.prompt_serializer import serialize_agent_prompt
from src.agent.state import AgentState
from src.environment.capabilities import EnvironmentCapabilities
from src.retrieval.corpus import PaperCorpus


def test_prompt_has_no_ground_truth_fields(fixture_corpus: PaperCorpus) -> None:
    """Prompt 仅从 AgentState/Observation/Corpus 构造，不存在 truth 参数入口。"""

    state = AgentState("t", "visible query", "visible query")
    prompt = serialize_agent_prompt(
        state, [], EnvironmentCapabilities.scifact(), fixture_corpus
    )
    forbidden = (
        "relevant_paper_ids",
        "relevance_grades",
        "qrels",
        "ground_truth",
        "reward_components",
        "first_relevant_rank",
    )
    assert not any(term in prompt for term in forbidden)


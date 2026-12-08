"""测试动态系统指令、候选数量和摘要字符限制。"""

from src.agent.actions import ActionType, AgentAction
from src.agent.prompt_serializer import PromptSerializerConfig, serialize_agent_prompt
from src.agent.prompts import build_system_prompt
from src.agent.state import AgentState
from src.environment.capabilities import EnvironmentCapabilities
from src.retrieval.corpus import PaperCorpus


def test_system_prompt_only_lists_enabled_actions() -> None:
    """SciFact system prompt 应含 HybridSearch，但不宣称 Rerank/ExpandCitation 可用。"""

    prompt = build_system_prompt(EnvironmentCapabilities.scifact())
    assert "HybridSearch" in prompt
    assert '"action": "Rerank"' not in prompt
    assert '"action": "ExpandCitation"' not in prompt


def test_prompt_candidate_and_abstract_limits(fixture_corpus: PaperCorpus) -> None:
    """只展示前两篇候选，摘要严格截断且动作历史可见。"""

    papers = list(fixture_corpus)
    state = AgentState(
        task_id="t",
        original_query="original",
        current_query="current",
        candidate_paper_ids=[paper.paper_id for paper in papers[:3]],
        action_history=[AgentAction(ActionType.KEYWORD_SEARCH, query="current", top_k=3)],
    )
    observation = {
        "action_type": "KeywordSearch",
        "retrieved_results": [
            {
                "paper_id": paper.paper_id,
                "title": paper.title,
                "source": "bm25",
                "rank": rank,
            }
            for rank, paper in enumerate(papers[:3], start=1)
        ],
        "message": "retrieval complete",
    }
    prompt = serialize_agent_prompt(
        state,
        [observation],
        EnvironmentCapabilities.scifact(),
        fixture_corpus,
        PromptSerializerConfig(max_candidate_papers=2, max_abstract_chars=12),
    )
    assert papers[0].paper_id in prompt and papers[1].paper_id in prompt
    assert papers[2].paper_id not in prompt
    assert (papers[0].abstract or "")[:12] in prompt
    assert (papers[0].abstract or "")[:13] not in prompt


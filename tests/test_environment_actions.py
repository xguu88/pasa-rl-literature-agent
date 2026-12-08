"""覆盖 Rewrite、两种 Search、Read、Stop 和最近排名候选记忆。"""

from src.agent.actions import ActionType, AgentAction
from src.environment.literature_env import LiteratureEnvironment
from src.evaluation.tasks import RetrievalTask


def test_rewrite_search_candidate_memory_and_duplicate_papers(
    fixture_environment: LiteratureEnvironment,
) -> None:
    """候选采用最近一次排名，累计 retrieved memory 对同一 paper_id 去重。"""

    task = RetrievalTask("bm25", "initial query", ["p-bm25"])
    fixture_environment.reset(task)
    state, observation, _, _, _ = fixture_environment.step(
        AgentAction(ActionType.REWRITE_QUERY, query="BM25 lexical ranking")
    )
    assert state.current_query == "BM25 lexical ranking"
    state, keyword, _, _, _ = fixture_environment.step(
        AgentAction(ActionType.KEYWORD_SEARCH, query=state.current_query, top_k=6)
    )
    keyword_ids = [item.paper_id for item in keyword.retrieved_results]
    assert state.candidate_paper_ids == keyword_ids
    assert len(state.retrieved_paper_ids) == len(set(state.retrieved_paper_ids))
    previously = set(state.retrieved_paper_ids)
    state, semantic, _, _, _ = fixture_environment.step(
        AgentAction(ActionType.SEMANTIC_SEARCH, query=state.current_query, top_k=6)
    )
    semantic_ids = [item.paper_id for item in semantic.retrieved_results]
    assert state.candidate_paper_ids == semantic_ids
    assert not (set(semantic.new_paper_ids) & previously)


def test_read_and_successful_stop(fixture_environment: LiteratureEnvironment) -> None:
    """ReadPaper 只返回 title+abstract，Stop 使用当前候选 Top-K 判定成功。"""

    task = RetrievalTask("bm25", "BM25 lexical keyword document ranking", ["p-bm25"])
    fixture_environment.reset(task)
    fixture_environment.step(
        AgentAction(ActionType.KEYWORD_SEARCH, query=task.question, top_k=10)
    )
    state, observation, _, _, _ = fixture_environment.step(
        AgentAction(ActionType.READ_PAPER, paper_id="p-bm25")
    )
    assert observation.read_paper is not None
    assert set(observation.read_paper) == {"paper_id", "title", "abstract"}
    assert state.read_paper_ids == ["p-bm25"]
    state, observation, reward, done, info = fixture_environment.step(
        AgentAction(ActionType.STOP)
    )
    assert done and info["success"] and reward > 0
    assert state.selected_paper_ids and observation.terminated


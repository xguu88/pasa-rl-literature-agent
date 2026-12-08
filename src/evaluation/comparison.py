"""复用统一 Evaluator 生成多 Retriever 指标与逐任务诊断。"""

from collections.abc import Mapping, Sequence
from typing import Any

from src.evaluation.evaluator import evaluate_retriever
from src.evaluation.tasks import RetrievalTask
from src.retrieval.base import Retriever


def _first_relevant_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> int | None:
    """返回第一篇相关论文的 1-based rank。"""

    return next(
        (rank for rank, paper_id in enumerate(retrieved_ids, start=1) if paper_id in relevant_ids),
        None,
    )


def compare_retrievers(
    retrievers: Mapping[str, Retriever],
    tasks: Sequence[RetrievalTask],
    top_k: int,
) -> dict[str, Any]:
    """用同一 evaluate_retriever 计算指标，并记录逐任务排名诊断。"""

    required = {"bm25", "dense", "hybrid"}
    if set(retrievers) != required:
        raise ValueError("retrievers 必须且只能包含 bm25、dense、hybrid")
    metrics = {
        name: evaluate_retriever(retriever, tasks, top_k).to_dict()
        for name, retriever in retrievers.items()
    }
    per_task: list[dict[str, Any]] = []
    for task in tasks:
        relevant = set(task.relevant_paper_ids)
        item: dict[str, Any] = {
            "task_id": task.task_id,
            "question": task.question,
            "relevant_paper_ids": list(task.relevant_paper_ids),
        }
        hits: dict[str, bool] = {}
        for name, retriever in retrievers.items():
            results = retriever.retrieve(task.question, top_k=top_k)
            retrieved_ids = [result.paper_id for result in results]
            first_rank = _first_relevant_rank(retrieved_ids, relevant)
            hits[name] = first_rank is not None
            item[name] = {
                "retrieved_ids": retrieved_ids,
                "first_relevant_rank": first_rank,
                "results": [
                    {
                        "paper_id": result.paper_id,
                        "score": result.score,
                        "rank": result.rank,
                    }
                    for result in results
                ],
            }
        if hits["hybrid"] and not hits["bm25"] and not hits["dense"]:
            case = "hybrid_rescued"
        elif hits["bm25"] and not hits["dense"]:
            case = "bm25_only_hit"
        elif hits["dense"] and not hits["bm25"]:
            case = "dense_only_hit"
        elif hits["bm25"] and hits["dense"]:
            case = "both_hit"
        elif not any(hits.values()):
            case = "all_failed"
        else:
            case = "hybrid_rescued"
        item["case"] = case
        per_task.append(item)
    return {"top_k": top_k, "metrics": metrics, "per_task": per_task}

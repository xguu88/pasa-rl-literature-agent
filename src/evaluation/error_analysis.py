"""基于三路 Top-K 排名生成可审计的检索错误类型与案例。"""

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from src.evaluation.tasks import RetrievalTask


def _first_relevant_rank(ids: Sequence[str], relevant: set[str], top_k: int) -> int | None:
    """返回 Top-K 中首个相关 ID 的 1-based rank。"""

    return next(
        (rank for rank, paper_id in enumerate(ids[:top_k], start=1) if paper_id in relevant),
        None,
    )


def analyze_retrieval_errors(
    tasks: Sequence[RetrievalTask],
    rankings: Mapping[str, Mapping[str, Sequence[str]]],
    *,
    top_k: int = 10,
) -> dict[str, Any]:
    """统计 BM25-only、Dense-only、Hybrid rescued、all failed 与 all hit。"""

    required = {"bm25", "dense", "hybrid"}
    if set(rankings) != required:
        raise ValueError("rankings 必须且只能包含 bm25、dense、hybrid")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k 必须是大于 0 的整数")
    counts: Counter[str] = Counter()
    cases: list[dict[str, Any]] = []
    for task in tasks:
        relevant = set(task.relevant_paper_ids)
        details: dict[str, Any] = {}
        hits: dict[str, bool] = {}
        for name in ("bm25", "dense", "hybrid"):
            if task.task_id not in rankings[name]:
                raise ValueError(f"{name} 缺少 task ranking: {task.task_id}")
            ids = list(rankings[name][task.task_id])[:top_k]
            first_rank = _first_relevant_rank(ids, relevant, top_k)
            hits[name] = first_rank is not None
            details[name] = {"retrieved_ids": ids, "first_relevant_rank": first_rank}
        if all(hits.values()):
            category = "all_hit"
        elif hits["bm25"] and not hits["dense"]:
            category = "bm25_only_hit"
        elif hits["dense"] and not hits["bm25"]:
            category = "dense_only_hit"
        elif hits["hybrid"] and not hits["bm25"] and not hits["dense"]:
            category = "hybrid_rescued"
        elif not any(hits.values()):
            category = "all_failed"
        else:
            category = "mixed_outcome"
        counts[category] += 1
        cases.append(
            {
                "task_id": task.task_id,
                "question": task.question,
                "relevant_paper_ids": list(task.relevant_paper_ids),
                "query_type": task.query_type,
                "category": category,
                **details,
            }
        )
    expected_categories = [
        "bm25_only_hit",
        "dense_only_hit",
        "hybrid_rescued",
        "all_failed",
        "all_hit",
    ]
    return {
        "top_k": top_k,
        "counts": {name: counts.get(name, 0) for name in expected_categories},
        "mixed_outcome": counts.get("mixed_outcome", 0),
        "cases": cases,
    }


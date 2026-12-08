"""实现 binary relevance 下的经典离线检索指标。"""

import math


def _validate_k(k: int) -> None:
    """统一检查截断深度为正整数。"""

    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k 必须是大于 0 的整数")


def hit_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Top-K 至少命中一个相关论文返回 1，否则返回 0。"""

    _validate_k(k)
    return float(any(paper_id in relevant_ids for paper_id in retrieved_ids[:k]))


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """返回 Top-K 命中的不同相关论文数除以全部相关论文数。"""

    _validate_k(k)
    if not relevant_ids:
        return 0.0
    hits = set(retrieved_ids[:k]) & relevant_ids
    return len(hits) / len(relevant_ids)


def mrr(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """返回首个相关论文排名的倒数；没有命中时返回 0。"""

    for rank, paper_id in enumerate(retrieved_ids, start=1):
        if paper_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """按 binary relevance 计算 DCG@K / IDCG@K，重复 ID 只首次计分。"""

    _validate_k(k)
    if not relevant_ids:
        return 0.0
    dcg = 0.0
    seen: set[str] = set()
    for rank, paper_id in enumerate(retrieved_ids[:k], start=1):
        if paper_id in relevant_ids and paper_id not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(paper_id)
    ideal_hits = min(k, len(relevant_ids))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def ndcg_at_k_graded(
    retrieved_ids: list[str],
    relevance: dict[str, float],
    k: int,
) -> float:
    """使用 gain=2^rel-1 和 log2(rank+1) 折损计算 graded NDCG@K。"""

    _validate_k(k)
    if not relevance:
        return 0.0
    for paper_id, grade in relevance.items():
        if not isinstance(paper_id, str) or not paper_id:
            raise ValueError("relevance keys 必须是非空字符串")
        if (
            isinstance(grade, bool)
            or not isinstance(grade, (int, float))
            or not math.isfinite(grade)
            or grade < 0
        ):
            raise ValueError("relevance grades 必须是非负有限数")
    dcg = 0.0
    seen: set[str] = set()
    for rank, paper_id in enumerate(retrieved_ids[:k], start=1):
        if paper_id in seen:
            continue
        seen.add(paper_id)
        grade = relevance.get(paper_id, 0.0)
        dcg += (2.0**grade - 1.0) / math.log2(rank + 1)
    ideal_grades = sorted((grade for grade in relevance.values() if grade > 0), reverse=True)[:k]
    idcg = sum(
        (2.0**grade - 1.0) / math.log2(rank + 1)
        for rank, grade in enumerate(ideal_grades, start=1)
    )
    return dcg / idcg if idcg else 0.0

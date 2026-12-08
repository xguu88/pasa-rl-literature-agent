"""离线任务、检索指标与 Retriever 聚合评估公共接口。"""

from src.evaluation.evaluator import RetrievalEvaluationResult, evaluate_retriever
from src.evaluation.comparison import compare_retrievers
from src.evaluation.metrics import hit_at_k, mrr, ndcg_at_k, ndcg_at_k_graded, recall_at_k
from src.evaluation.tasks import RetrievalTask, load_tasks_jsonl
from src.evaluation.reranker_analysis import CandidatePoolMetrics, evaluate_candidate_pool

__all__ = [
    "RetrievalTask",
    "load_tasks_jsonl",
    "hit_at_k",
    "recall_at_k",
    "mrr",
    "ndcg_at_k",
    "ndcg_at_k_graded",
    "RetrievalEvaluationResult",
    "evaluate_retriever",
    "compare_retrievers",
    "CandidatePoolMetrics",
    "evaluate_candidate_pool",
]

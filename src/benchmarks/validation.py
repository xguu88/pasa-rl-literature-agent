"""实现外部 benchmark 文档、query 与 qrels 的跨文件严格校验。"""

import math
from collections import Counter, defaultdict
from collections.abc import Sequence

from src.benchmarks.types import BenchmarkQrel, ExternalDocument, ExternalQuery


class BenchmarkValidationError(ValueError):
    """集中携带一个或多个可审计 benchmark 数据问题。"""

    def __init__(self, issues: str | Sequence[str]) -> None:
        """构造多行详细错误报告。"""

        self.issues = [issues] if isinstance(issues, str) else list(issues)
        super().__init__("Benchmark validation failed:\n- " + "\n- ".join(self.issues))


def validate_benchmark(
    documents: Sequence[ExternalDocument],
    queries: Sequence[ExternalQuery],
    qrels: Sequence[BenchmarkQrel],
) -> None:
    """检查唯一性、跨文件引用、正相关真值、空文本和重复 qrel。"""

    issues: list[str] = []
    document_counts = Counter(document.document_id for document in documents)
    query_counts = Counter(query.query_id for query in queries)
    duplicate_documents = sorted(key for key, count in document_counts.items() if count > 1)
    duplicate_queries = sorted(key for key, count in query_counts.items() if count > 1)
    if duplicate_documents:
        issues.append(f"duplicate corpus IDs: {duplicate_documents}")
    if duplicate_queries:
        issues.append(f"duplicate query IDs: {duplicate_queries}")

    for index, document in enumerate(documents, start=1):
        if not isinstance(document.document_id, str) or not document.document_id.strip():
            issues.append(f"corpus record {index}: document ID must be non-empty")
        if not isinstance(document.title, str) or not isinstance(document.text, str):
            issues.append(f"corpus ID {document.document_id!r}: title/text must be strings")
        elif not document.title.strip() and not document.text.strip():
            issues.append(f"corpus ID {document.document_id!r}: title and text cannot both be empty")
        if not isinstance(document.metadata, dict):
            issues.append(f"corpus ID {document.document_id!r}: metadata must be object")
    for index, query in enumerate(queries, start=1):
        if not isinstance(query.query_id, str) or not query.query_id.strip():
            issues.append(f"query record {index}: query ID must be non-empty")
        if not isinstance(query.text, str) or not query.text.strip():
            issues.append(f"query ID {query.query_id!r}: query text must be non-empty")
        allowed_query_types = {
            "lexical_exact",
            "semantic_paraphrase",
            "abbreviation",
            "method_identification",
            "survey_vs_original",
            "citation_trace",
            "cross_domain",
            "ambiguous_term",
        }
        if query.query_type is not None and query.query_type not in allowed_query_types:
            issues.append(f"query ID {query.query_id!r}: unsupported query_type")

    document_ids = set(document_counts)
    query_ids = set(query_counts)
    seen_pairs: set[tuple[str, str]] = set()
    positive_by_query: dict[str, set[str]] = defaultdict(set)
    for index, qrel in enumerate(qrels, start=1):
        pair = (qrel.query_id, qrel.corpus_id)
        if pair in seen_pairs:
            issues.append(f"qrel record {index}: duplicate qrel {pair}")
        seen_pairs.add(pair)
        if qrel.query_id not in query_ids:
            issues.append(f"qrel record {index}: missing query {qrel.query_id!r}")
        if qrel.corpus_id not in document_ids:
            issues.append(f"qrel record {index}: missing corpus document {qrel.corpus_id!r}")
        if (
            isinstance(qrel.relevance, bool)
            or not isinstance(qrel.relevance, (int, float))
            or not math.isfinite(qrel.relevance)
            or qrel.relevance < 0
        ):
            issues.append(f"qrel record {index}: relevance must be non-negative finite number")
        elif qrel.relevance > 0:
            positive_by_query[qrel.query_id].add(qrel.corpus_id)
        if qrel.split is not None and qrel.split not in {"train", "dev", "test"}:
            issues.append(f"qrel record {index}: unsupported split {qrel.split!r}")
    for query_id in sorted(query_ids):
        if not positive_by_query.get(query_id):
            issues.append(f"query {query_id!r}: no relevant document with relevance > 0")
    if issues:
        raise BenchmarkValidationError(issues)

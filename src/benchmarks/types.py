"""定义 benchmark 转换、qrel、manifest 与 split 使用的纯数据结构。"""

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True, frozen=True)
class ExternalDocument:
    """适配器内部使用的外部文档规范结构。"""

    document_id: str
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class ExternalQuery:
    """适配器内部使用的外部 query 规范结构。"""

    query_id: str
    text: str
    query_type: str | None = None


@dataclass(slots=True, frozen=True)
class BenchmarkQrel:
    """保存一个 query-document 的原始 graded relevance 与 split。"""

    query_id: str
    corpus_id: str
    relevance: float
    split: str | None = None


@dataclass(slots=True)
class BenchmarkConversionReport:
    """记录成功转换规模、异常计数和 relevance 分布。"""

    num_documents: int
    num_queries: int
    num_qrels: int
    queries_without_relevant: int = 0
    qrels_missing_document: int = 0
    duplicate_documents: int = 0
    duplicate_queries: int = 0
    relevance_distribution: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 兼容字典。"""

        return asdict(self)


@dataclass(slots=True)
class BenchmarkManifest:
    """描述已处理 benchmark 的来源格式、规模、split 和语料指纹。"""

    dataset_name: str
    source_format: str
    num_documents: int
    num_queries: int
    num_qrels: int
    converted_at: str
    corpus_fingerprint: str
    split_source: str
    split_seed: int | None
    splits: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        """转换为不包含本机绝对路径的 manifest 字典。"""

        return asdict(self)


@dataclass(slots=True)
class BenchmarkSplitResult:
    """保存 train/dev/test 任务和 split 来源。"""

    train: list[Any]
    dev: list[Any]
    test: list[Any]
    source: str
    seed: int | None

    def counts(self) -> dict[str, int]:
        """返回各 split 任务数量。"""

        return {"train": len(self.train), "dev": len(self.dev), "test": len(self.test)}

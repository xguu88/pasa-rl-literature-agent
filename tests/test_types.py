"""测试论文与轻量检索结果的数据字段和序列化行为。"""

import json

from src.retrieval.paper import PaperDocument
from src.retrieval.types import RetrievalResult, RetrievalSource


def test_paper_document_round_trip() -> None:
    """论文数据应保留 Optional 字段和引用 ID 列表。"""

    paper = PaperDocument(
        paper_id="arxiv:1706.03762",
        title="Attention Is All You Need",
        doi=None,
        references=["p0"],
        citations=["p2"],
    )
    restored = PaperDocument.from_dict(json.loads(json.dumps(paper.to_dict())))
    assert restored == paper
    assert restored.doi is None


def test_retrieval_result_is_lightweight_and_serializable() -> None:
    """检索结果应标识来源且不包含论文正文。"""

    result = RetrievalResult(
        paper_id="p1",
        title="Title",
        score=0.9,
        rank=1,
        source=RetrievalSource.RRF,
    )
    data = result.to_dict()
    assert data["source"] == "rrf"
    assert "abstract" not in data
    json.dumps(data)


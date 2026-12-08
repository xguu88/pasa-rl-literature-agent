"""测试论文 JSONL 正常加载、严格校验、唯一性和查询接口。"""

from pathlib import Path

import pytest

from src.retrieval.corpus import PaperCorpus
from src.retrieval.validation import CorpusValidationError


FIXTURES = Path(__file__).parent / "fixtures"


def test_corpus_loads_and_iterates_in_file_order() -> None:
    """fixture 应加载为按原始顺序遍历的 paper_id 索引。"""

    corpus = PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl")
    assert len(corpus) == 10
    assert corpus.get("p-transformer") is not None
    assert next(iter(corpus)).paper_id == "p-transformer"


def test_require_returns_paper_or_raises() -> None:
    """require 对未知论文应抛出带 ID 的 KeyError。"""

    corpus = PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl")
    assert corpus.require("p-bm25").title.startswith("BM25")
    with pytest.raises(KeyError, match="missing"):
        corpus.require("missing")


def test_duplicate_paper_id_reports_line() -> None:
    """重复 ID 错误应包含第二条记录行号和 paper_id。"""

    with pytest.raises(CorpusValidationError) as captured:
        PaperCorpus.from_jsonl(FIXTURES / "duplicate_papers.jsonl")
    assert "line 2" in str(captured.value)
    assert "paper_id=p1" in str(captured.value)
    assert "duplicate" in str(captured.value)


def test_invalid_references_reports_context() -> None:
    """references 不是 list[str] 时不得静默转换。"""

    with pytest.raises(CorpusValidationError) as captured:
        PaperCorpus.from_jsonl(FIXTURES / "invalid_references.jsonl")
    message = str(captured.value)
    assert "line 1" in message
    assert "paper_id=p1" in message
    assert "references must be list[str]" in message


def test_invalid_json_reports_line() -> None:
    """非法 JSON 必须转换为带行号的 CorpusValidationError。"""

    with pytest.raises(CorpusValidationError, match="line 1"):
        PaperCorpus.from_jsonl(FIXTURES / "invalid_paper_json.jsonl")

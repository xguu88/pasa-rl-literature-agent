"""测试轻量 tokenizer 的 Unicode、大小写、单词、数字和标点规则。"""

import pytest

from src.retrieval.tokenization import tokenize


def test_tokenizer_normalizes_expected_example() -> None:
    """连字符和括号应删除，英文与数字 token 应保留并小写。"""

    assert tokenize("Graph-Based Retrieval for LLMs (2025)") == [
        "graph",
        "based",
        "retrieval",
        "for",
        "llms",
        "2025",
    ]


def test_tokenizer_nfkc_and_empty_punctuation() -> None:
    """全角字符应规范化，纯标点不产生 token。"""

    assert tokenize("ＢＭ２５，ＲＡＧ！") == ["bm25", "rag"]
    assert tokenize("--- ... ()") == []


def test_tokenizer_rejects_non_string() -> None:
    """错误输入类型不得被隐式字符串化。"""

    with pytest.raises(TypeError):
        tokenize(2025)  # type: ignore[arg-type]


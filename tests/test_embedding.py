"""测试 TextEmbedder 契约和确定性 HashingTextEmbedder。"""

import numpy as np
import pytest
import builtins
import sys
from types import ModuleType

from src.retrieval.embedding import TextEmbedder
from src.retrieval.sentence_transformer_embedder import EmbeddingModelUnavailableError
from src.retrieval.sentence_transformer_embedder import EmbeddingDependencyError
from src.retrieval.sentence_transformer_embedder import SentenceTransformerEmbedder
from src.retrieval.testing import HashingTextEmbedder


def test_hash_embedding_shape_and_determinism() -> None:
    """相同文本必须得到严格相同的固定维度 float32 数组。"""

    embedder: TextEmbedder = HashingTextEmbedder(dimension=64)
    first = embedder.encode(["dense retrieval", "BM25"])
    second = embedder.encode(["dense retrieval", "BM25"])
    assert first.shape == (2, 64)
    assert first.dtype == np.float32
    assert np.array_equal(first, second)


def test_hash_embedding_reflects_token_overlap() -> None:
    """共享 token 的文本应比完全不同文本具有更高基础点积。"""

    embedder = HashingTextEmbedder(dimension=512)
    vectors = embedder.encode(["dense retrieval", "dense retrieval system", "cooking recipe"])
    assert float(vectors[0] @ vectors[1]) > float(vectors[0] @ vectors[2])


def test_hash_embedding_empty_text_is_safe_zero_vector() -> None:
    """空文本编码为零向量且不得产生 NaN。"""

    vector = HashingTextEmbedder(dimension=16).encode([""])[0]
    assert np.array_equal(vector, np.zeros(16, dtype=np.float32))
    assert np.all(np.isfinite(vector))


def test_sentence_transformer_missing_dependency_is_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """模拟缺少 sentence_transformers 时必须抛出专门依赖异常。"""

    original_import = builtins.__import__

    def blocked_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "sentence_transformers":
            raise ImportError("simulated missing dependency")
        return original_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "sentence_transformers", raising=False)
    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(EmbeddingDependencyError):
        SentenceTransformerEmbedder("local-model")


def test_sentence_transformer_does_not_download_unconfigured_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """不存在的本地路径必须在 import/model 加载前明确拒绝。"""

    fake_module = ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    with pytest.raises(EmbeddingModelUnavailableError):
        SentenceTransformerEmbedder("definitely-not-a-local-model-directory")

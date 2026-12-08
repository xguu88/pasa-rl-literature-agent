"""测试 Dense 索引三文件保存、加载和所有关键 mismatch 拒绝逻辑。"""

import json
from contextlib import contextmanager
from pathlib import Path
from collections.abc import Iterator

import numpy as np
import pytest

from src.retrieval.corpus import PaperCorpus
from src.retrieval.dense_index import DenseIndexValidationError, load_dense_index
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.testing import HashingTextEmbedder


FIXTURES = Path(__file__).parent / "fixtures"
INDEX_DIR = FIXTURES / "dense_index_test"
INDEX_FILES = ("embeddings.npy", "paper_ids.json", "metadata.json")


@contextmanager
def clean_index_dir() -> Iterator[Path]:
    """在预建可写目录中清理三个已知文件，避免 Windows tempfile ACL 问题。"""

    for name in INDEX_FILES:
        (INDEX_DIR / name).unlink(missing_ok=True)
    try:
        yield INDEX_DIR
    finally:
        for name in INDEX_FILES:
            (INDEX_DIR / name).unlink(missing_ok=True)


def test_dense_index_save_and_load_round_trip() -> None:
    """三文件索引应无损恢复向量和论文顺序。"""

    corpus = PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl")
    embedder = HashingTextEmbedder(dimension=64)
    retriever = DenseRetriever(corpus, embedder)
    with clean_index_dir() as index_dir:
        retriever.save_index(index_dir)
        assert {path.name for path in index_dir.iterdir() if path.name != ".gitkeep"} == {
            "embeddings.npy",
            "paper_ids.json",
            "metadata.json",
        }
        loaded = DenseRetriever.from_index(corpus, embedder, index_dir)
        assert loaded.paper_ids == retriever.paper_ids
        assert np.array_equal(loaded.document_embeddings, retriever.document_embeddings)


def test_dense_index_rejects_fingerprint_and_model_mismatch() -> None:
    """语料指纹或模型标识不一致时不得静默加载。"""

    corpus = PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl")
    embedder = HashingTextEmbedder(dimension=32)
    retriever = DenseRetriever(corpus, embedder)
    with clean_index_dir() as index_dir:
        retriever.save_index(index_dir)
        with pytest.raises(DenseIndexValidationError, match="fingerprint"):
            load_dense_index(
                index_dir,
                expected_corpus_fingerprint="wrong",
                expected_embedding_model=embedder.model_identifier,
            )
        with pytest.raises(DenseIndexValidationError, match="model"):
            load_dense_index(
                index_dir,
                expected_corpus_fingerprint=retriever.fingerprint,
                expected_embedding_model="wrong-model",
            )


def test_dense_index_rejects_duplicate_ids_and_row_mismatch() -> None:
    """paper_ids 重复或数量与 embedding rows 不一致必须拒绝。"""

    corpus = PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl")
    embedder = HashingTextEmbedder(dimension=16)
    retriever = DenseRetriever(corpus, embedder)
    with clean_index_dir() as index_dir:
        retriever.save_index(index_dir)
        ids_path = index_dir / "paper_ids.json"
        ids = json.loads(ids_path.read_text(encoding="utf-8"))
        original_ids = list(ids)
        ids[1] = ids[0]
        ids_path.write_text(json.dumps(ids), encoding="utf-8")
        with pytest.raises(DenseIndexValidationError, match="重复"):
            load_dense_index(
                index_dir,
                expected_corpus_fingerprint=retriever.fingerprint,
                expected_embedding_model=embedder.model_identifier,
            )
        ids_path.write_text(json.dumps(original_ids[:-1]), encoding="utf-8")
        with pytest.raises(DenseIndexValidationError, match="数量不一致"):
            load_dense_index(
                index_dir,
                expected_corpus_fingerprint=retriever.fingerprint,
                expected_embedding_model=embedder.model_identifier,
            )

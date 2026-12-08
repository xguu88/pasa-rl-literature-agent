"""测试 CrossEncoderReranker 排序、稳定 tie、文本边界与 metadata。"""

from pathlib import Path

from src.retrieval.corpus import PaperCorpus
from src.retrieval.cross_encoder_reranker import (
    CrossEncoderReranker,
    build_reranker_document_text,
)
from src.retrieval.testing import DeterministicPairScorer
from src.retrieval.types import RetrievalResult, RetrievalSource


FIXTURES = Path(__file__).parent / "fixtures"


def test_reranker_orders_scores_preserves_candidates_and_metadata() -> None:
    """高分候选前移，原始 RRF provenance 和新增重排字段同时保留。"""

    corpus = PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl")
    papers = list(corpus)[:3]
    query = "fixed query"
    scores = {
        (query, build_reranker_document_text(paper.title, paper.abstract)): score
        for paper, score in zip(papers, (0.2, 0.9, 0.4))
    }
    candidates = [
        RetrievalResult(
            paper.paper_id,
            paper.title,
            score=1.0 / rank,
            rank=rank,
            source=RetrievalSource.RRF,
            metadata={"bm25_rank": rank, "dense_rank": rank + 1, "rrf_score": 1.0 / rank},
        )
        for rank, paper in enumerate(papers, start=1)
    ]
    results = CrossEncoderReranker(corpus, DeterministicPairScorer(scores)).rerank(
        query, candidates, top_k=2
    )
    assert [item.paper_id for item in results] == [papers[1].paper_id, papers[2].paper_id]
    assert {item.paper_id for item in results} <= {item.paper_id for item in candidates}
    assert results[0].metadata["pre_rerank_rank"] == 2
    assert results[0].metadata["reranked_rank"] == 1
    assert results[0].metadata["reranker_score"] == results[0].score
    assert {"bm25_rank", "dense_rank", "rrf_score"} <= set(results[0].metadata)


def test_reranker_stable_tie_preserves_candidate_order() -> None:
    """完全同分时不得用 paper_id 等字段扰动基础候选顺序。"""

    corpus = PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl")
    papers = list(corpus)[:3]
    candidates = [
        RetrievalResult(paper.paper_id, paper.title, rank=rank)
        for rank, paper in enumerate(reversed(papers), start=1)
    ]
    results = CrossEncoderReranker(corpus, DeterministicPairScorer()).rerank(
        "tie query", candidates, top_k=3
    )
    assert [item.paper_id for item in results] == [item.paper_id for item in candidates]


def test_reranker_document_text_excludes_labels_and_graph_fields() -> None:
    """统一文本只含 title+abstract，不泄漏关键词、引用或 qrels。"""

    text = build_reranker_document_text("TITLE", "ABSTRACT")
    assert text == "TITLE\nABSTRACT"
    assert "qrels" not in text and "references" not in text and "citations" not in text


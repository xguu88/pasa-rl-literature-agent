"""测试引用图中 references 与 citations 的双向一致性。"""

import pytest

from src.retrieval.citation_graph import CitationGraph, build_citation_graph
from src.retrieval.paper import PaperDocument


def test_edge_direction_is_bidirectional() -> None:
    """source 引用 target 时两种查询必须返回相反端点。"""

    graph = CitationGraph()
    graph.add_edge("source", "target")
    assert graph.get_references("source") == ["target"]
    assert graph.get_citations("target") == ["source"]
    assert graph.expand("source", "references", 10) == ["target"]
    assert graph.expand("target", "citations", 10) == ["source"]


def test_add_paper_imports_declared_relations() -> None:
    """论文元数据中的引用与被引列表应写入对应方向。"""

    graph = CitationGraph()
    paper = PaperDocument(
        paper_id="p1",
        title="Paper One",
        references=["p0"],
        citations=["p2"],
    )
    graph.add_paper(paper)
    assert graph.get_references("p1") == ["p0"]
    assert graph.get_citations("p1") == ["p2"]
    assert graph.get_paper("p1") is paper


def test_expand_validates_arguments_and_limit() -> None:
    """展开方向和最大结果数必须合法，并应用稳定截断。"""

    graph = CitationGraph()
    graph.add_edge("p", "b")
    graph.add_edge("p", "a")
    assert graph.expand("p", "references", 1) == ["a"]
    with pytest.raises(ValueError):
        graph.expand("p", "both", 1)
    with pytest.raises(ValueError):
        graph.expand("p", "references", 0)


def test_builder_records_missing_targets_duplicates_and_self_citations() -> None:
    """缺失目标不中断构图，并统计重复边和自引用。"""

    papers = [
        PaperDocument(
            paper_id="a",
            title="A",
            references=["b", "missing", "missing", "a"],
        ),
        PaperDocument(paper_id="b", title="B"),
    ]
    graph, stats = build_citation_graph(papers)
    assert graph.get_references("a") == ["a", "b", "missing"]
    assert graph.get_citations("missing") == ["a"]
    assert stats.num_papers == 2
    assert stats.num_edges == 3
    assert stats.num_missing_targets == 1
    assert stats.duplicate_edges == 1
    assert stats.self_citations == 1

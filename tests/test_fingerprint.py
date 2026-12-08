"""测试 corpus fingerprint 的顺序稳定性和内容敏感性。"""

from dataclasses import replace
from pathlib import Path

from src.retrieval.corpus import PaperCorpus
from src.retrieval.fingerprint import corpus_fingerprint


FIXTURES = Path(__file__).parent / "fixtures"


def test_fingerprint_ignores_corpus_order() -> None:
    """相同论文换行或遍历顺序变化不得改变指纹。"""

    papers = list(PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl"))
    assert corpus_fingerprint(papers) == corpus_fingerprint(list(reversed(papers)))


def test_fingerprint_changes_with_retrieval_content() -> None:
    """标题、摘要或关键词变化必须改变指纹。"""

    papers = list(PaperCorpus.from_jsonl(FIXTURES / "papers.jsonl"))
    changed = [replace(papers[0], title=papers[0].title + " changed"), *papers[1:]]
    assert corpus_fingerprint(papers) != corpus_fingerprint(changed)


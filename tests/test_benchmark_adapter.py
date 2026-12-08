"""测试 BEIR-style adapter 到项目标准 papers/tasks/manifest 的完整转换。"""

import json
from contextlib import contextmanager
from collections.abc import Iterator
from pathlib import Path

from src.benchmarks.beir_adapter import BEIRAdapter
from src.evaluation.tasks import load_tasks_jsonl
from src.retrieval.corpus import PaperCorpus


FIXTURES = Path(__file__).parent / "fixtures"
SOURCE = FIXTURES / "beir_sample"
OUTPUT = FIXTURES / "beir_processed_test"
GENERATED_FILES = (
    "papers.jsonl",
    "train_tasks.jsonl",
    "dev_tasks.jsonl",
    "test_tasks.jsonl",
    "benchmark_manifest.json",
    "conversion_report.json",
)


@contextmanager
def clean_output() -> Iterator[Path]:
    """只清理 adapter 生成的已知文件，保留预建可写目录。"""

    for name in GENERATED_FILES:
        (OUTPUT / name).unlink(missing_ok=True)
    try:
        yield OUTPUT
    finally:
        for name in GENERATED_FILES:
            (OUTPUT / name).unlink(missing_ok=True)


def test_beir_adapter_conversion_and_qrels_mapping() -> None:
    """corpus、queries、graded qrels 和原始 split 应正确转换。"""

    with clean_output() as output:
        report = BEIRAdapter("beir-sample").convert(SOURCE, output)
        assert report.num_documents == 6
        assert report.num_queries == 4
        assert report.num_qrels == 6
        assert report.relevance_distribution == {"1": 2, "2": 2, "3": 2}
        corpus = PaperCorpus.from_jsonl(output / "papers.jsonl")
        assert corpus.require("d1").abstract.startswith("A neural architecture")
        assert corpus.require("d1").authors == []
        assert corpus.require("d6").title == ""
        train = load_tasks_jsonl(output / "train_tasks.jsonl")
        assert [task.task_id for task in train] == ["q1"]
        assert train[0].relevant_paper_ids == ["d1", "d2"]
        assert train[0].relevance_grades == {"d1": 3.0, "d2": 1.0}
        assert train[0].query_type == "lexical_exact"


def test_manifest_has_fingerprint_and_no_absolute_source_path() -> None:
    """manifest 应记录规模、原始 split 和 fingerprint，但不写本机源路径。"""

    with clean_output() as output:
        BEIRAdapter("beir-sample").convert(SOURCE, output)
        manifest_text = (output / "benchmark_manifest.json").read_text(encoding="utf-8")
        manifest = json.loads(manifest_text)
        assert manifest["dataset_name"] == "beir-sample"
        assert manifest["source_format"] == "beir-style"
        assert manifest["split_source"] == "original"
        assert manifest["split_seed"] is None
        assert manifest["splits"] == {"train": 1, "dev": 1, "test": 2}
        assert len(manifest["corpus_fingerprint"]) == 64
        assert str(SOURCE.resolve()) not in manifest_text

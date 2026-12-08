"""定义严格、无答案生成字段的离线检索任务 JSONL 加载器。"""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


class TaskValidationError(ValueError):
    """携带任务 JSONL 行号和可用 task_id 的校验错误。"""

    def __init__(self, reason: str, line_number: int, task_id: str | None = None) -> None:
        """构造可定位坏任务记录的错误消息。"""

        self.reason = reason
        self.line_number = line_number
        self.task_id = task_id
        super().__init__(
            f"Invalid task at line {line_number}: task_id={task_id or '<unknown>'}; reason={reason}"
        )


@dataclass(slots=True)
class RetrievalTask:
    """一个自然语言检索问题及其非空相关论文真值。"""

    task_id: str
    question: str
    relevant_paper_ids: list[str]
    relevance_grades: dict[str, float] | None = None
    query_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSONL 兼容字典。"""

        return asdict(self)


def _validate_task(raw: Any, line_number: int) -> RetrievalTask:
    """严格检查单条任务，不转换错误类型。"""

    if not isinstance(raw, dict):
        raise TaskValidationError("JSON value must be an object", line_number)
    raw_id = raw.get("task_id")
    task_id = raw_id if isinstance(raw_id, str) else None
    allowed = {
        "task_id",
        "question",
        "relevant_paper_ids",
        "relevance_grades",
        "query_type",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise TaskValidationError(
            f"unknown fields: {', '.join(sorted(unknown))}", line_number, task_id
        )
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise TaskValidationError("task_id must be a non-empty string", line_number, task_id)
    question = raw.get("question")
    if not isinstance(question, str) or not question.strip():
        raise TaskValidationError("question must be a non-empty string", line_number, task_id)
    relevant = raw.get("relevant_paper_ids")
    if (
        not isinstance(relevant, list)
        or not relevant
        or any(not isinstance(item, str) or not item.strip() for item in relevant)
    ):
        raise TaskValidationError(
            "relevant_paper_ids must be a non-empty list[str]", line_number, task_id
        )
    grades = raw.get("relevance_grades")
    if grades is not None:
        if not isinstance(grades, dict):
            raise TaskValidationError("relevance_grades must be object or null", line_number, task_id)
        normalized_grades: dict[str, float] = {}
        for paper_id, grade in grades.items():
            if not isinstance(paper_id, str) or not paper_id.strip():
                raise TaskValidationError(
                    "relevance_grades keys must be non-empty strings", line_number, task_id
                )
            if (
                isinstance(grade, bool)
                or not isinstance(grade, (int, float))
                or not math.isfinite(grade)
                or grade < 0
            ):
                raise TaskValidationError(
                    "relevance grades must be non-negative finite numbers",
                    line_number,
                    task_id,
                )
            normalized_grades[paper_id] = float(grade)
        positive_ids = {paper_id for paper_id, grade in normalized_grades.items() if grade > 0}
        if positive_ids != set(relevant):
            raise TaskValidationError(
                "positive relevance_grades must match relevant_paper_ids",
                line_number,
                task_id,
            )
        grades = normalized_grades
    query_type = raw.get("query_type")
    allowed_query_types = {
        "lexical_exact",
        "semantic_paraphrase",
        "abbreviation",
        "method_identification",
        "survey_vs_original",
        "citation_trace",
        "cross_domain",
        "ambiguous_term",
    }
    if query_type is not None and query_type not in allowed_query_types:
        raise TaskValidationError("query_type is not supported", line_number, task_id)
    return RetrievalTask(raw_id, question, list(relevant), grades, query_type)


def load_tasks_jsonl(path: str | Path) -> list[RetrievalTask]:
    """逐行加载 UTF-8 任务 JSONL，并检测重复 task_id。"""

    task_path = Path(path)
    tasks: list[RetrievalTask] = []
    seen: set[str] = set()
    with task_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise TaskValidationError("blank line is not allowed", line_number)
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TaskValidationError(f"invalid JSON: {exc.msg}", line_number) from exc
            task = _validate_task(raw, line_number)
            if task.task_id in seen:
                raise TaskValidationError("duplicate task_id", line_number, task.task_id)
            seen.add(task.task_id)
            tasks.append(task)
    return tasks

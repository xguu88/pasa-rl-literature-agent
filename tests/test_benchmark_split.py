"""测试原始 split 保留与无 split 时的 seed 确定性生成。"""

from src.benchmarks.split import split_tasks
from src.evaluation.tasks import RetrievalTask


def _tasks() -> list[RetrievalTask]:
    """构造六个最小任务。"""

    return [RetrievalTask(f"q{index}", f"question {index}", [f"d{index}"]) for index in range(6)]


def test_explicit_split_is_preserved() -> None:
    """benchmark 自带 train/dev/test 时不得重新随机拆分。"""

    tasks = _tasks()
    mapping = {"q0": "train", "q1": "train", "q2": "dev", "q3": "test", "q4": "test", "q5": "test"}
    result = split_tasks(tasks, explicit_splits=mapping)
    assert result.source == "original"
    assert result.seed is None
    assert result.counts() == {"train": 2, "dev": 1, "test": 3}


def test_generated_split_is_deterministic() -> None:
    """相同 seed 与任务集合必须产生相同拆分，并标记 generated。"""

    first = split_tasks(_tasks(), seed=123)
    second = split_tasks(list(reversed(_tasks())), seed=123)
    assert first.source == "generated"
    assert first.seed == 123
    assert [[task.task_id for task in group] for group in (first.train, first.dev, first.test)] == [
        [task.task_id for task in group] for group in (second.train, second.dev, second.test)
    ]
    assert all(first.counts()[name] > 0 for name in ("train", "dev", "test"))


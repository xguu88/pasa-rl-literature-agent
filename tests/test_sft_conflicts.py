"""验证 identical prompt 的 exact duplicate 与 conflicting target 清理。"""

from copy import deepcopy

from src.training.sft_audit import (
    analyze_conflicting_supervision,
    resolve_conflicting_supervision,
)
from tests.fake_qwen_tokenizer import make_sample


def _annotate(sample, sample_id, trajectory_id, role_order):
    """补齐冲突 resolver 使用的轨迹与分数字段。"""

    copied = deepcopy(sample)
    copied["sample_id"] = sample_id
    copied["task_id"] = "task-1"
    copied["trajectory_id"] = trajectory_id
    copied["metadata"]["trajectory_reward"] = role_order
    return copied


def test_conflict_audit_and_resolution_keep_one_canonical_target() -> None:
    """同 prompt 的两个 target 与一个 exact duplicate 最终只能保留一条。"""

    primary = _annotate(make_sample(), "a", "primary-trajectory", 1.0)
    exact = _annotate(make_sample(), "b", "alternative-1", 10.0)
    conflict = _annotate(
        make_sample('{"action":"KeywordSearch","query":"x"}'),
        "c",
        "alternative-2",
        20.0,
    )
    before = analyze_conflicting_supervision([primary, exact, conflict])
    assert before["duplicate_prompt_groups"] == 1
    assert before["exact_duplicate_sample_count"] == 1
    assert before["conflicting_prompt_groups"] == 1
    resolved, stats = resolve_conflicting_supervision([primary, exact, conflict])
    after = analyze_conflicting_supervision(resolved)
    assert len(resolved) == 1
    assert resolved[0]["sample_id"] == "a"
    assert stats["deduplicated_count"] == 2
    assert after["conflicting_prompt_groups"] == 0
    assert after["exact_duplicate_sample_count"] == 0

"""评估 SFT 模型输出的 JSON 语法、Action 合法性与目标一致性。"""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from src.agent.parser import parse_action


@dataclass(slots=True)
class SFTGenerationMetrics:
    """保存结构化 Action 生成指标；不使用 qrels 或 reward。"""

    num_samples: int
    json_parse_rate: float
    action_validation_rate: float
    action_type_accuracy: float
    exact_target_match_rate: float
    predicted_action_distribution: dict[str, int]
    action_type_confusion: dict[str, dict[str, int]]

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 兼容字典。"""

        return asdict(self)


def evaluate_sft_generations(#拿**模型输出文本`generated_texts`** 和数据集样本里的标准答案做对比，计算一批指标，输出结构化指标对象
    generated_texts: Sequence[str],
    samples: Sequence[Mapping[str, Any]],
) -> SFTGenerationMetrics:
    """将生成文本与 assistant target 对齐评估，不读取 benchmark 标签。"""

    if len(generated_texts) != len(samples):
        raise ValueError("generated_texts 与 samples 数量必须一致")
    if not samples:
        raise ValueError("samples 不能为空")
    json_ok = validation_ok = type_ok = exact_ok = 0
    predicted: Counter[str] = Counter()
    confusion: dict[str, Counter[str]] = {}
    for text, sample in zip(generated_texts, samples):
        target = sample["messages"][2]["content"]
        expected_action = parse_action(target).action.value
        confusion.setdefault(expected_action, Counter())
        try:
            payload = json.loads(text.strip())
            json_ok += 1
            if not isinstance(payload, dict):
                raise ValueError("JSON 顶层不是对象")
        except (json.JSONDecodeError, TypeError, ValueError):
            confusion[expected_action]["<json_error>"] += 1
            continue
        try:
            action = parse_action(text)
        except ValueError:
            confusion[expected_action]["<invalid_action>"] += 1
            continue
        validation_ok += 1
        action_type = action.action.value
        predicted[action_type] += 1
        confusion[expected_action][action_type] += 1
        if action_type == expected_action:
            type_ok += 1
        if text.strip() == target.strip():
            exact_ok += 1
    count = len(samples)
    return SFTGenerationMetrics(
        num_samples=count,
        json_parse_rate=json_ok / count,
        action_validation_rate=validation_ok / count,
        action_type_accuracy=type_ok / count,
        exact_target_match_rate=exact_ok / count,
        predicted_action_distribution=dict(sorted(predicted.items())),
        action_type_confusion={
            expected: dict(sorted(values.items()))
            for expected, values in sorted(confusion.items())
        },
    )

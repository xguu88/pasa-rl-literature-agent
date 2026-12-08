"""验证 SFT generation 的 JSON、Action 与 action-type 指标。"""

import pytest

from src.evaluation.sft_generation_eval import evaluate_sft_generations
from tests.fake_qwen_tokenizer import make_sample


def test_generation_metrics_distinguish_json_and_action_validity() -> None:
    """合法 JSON 但非法 Action 不应计入 Action validation。"""

    samples = [
        make_sample('{"action":"Stop","candidate_ids":[]}'),
        make_sample('{"action":"KeywordSearch","query":"x"}'),
        make_sample('{"action":"SemanticSearch","query":"x"}'),
    ]
    generated = [
        '{"action":"Stop","candidate_ids":[]}',
        '{"action":"Stop","candidate_ids":[]}',
        '{"action":"Unknown"}',
    ]
    metrics = evaluate_sft_generations(generated, samples)
    assert metrics.json_parse_rate == 1.0
    assert metrics.action_validation_rate == pytest.approx(2 / 3)
    assert metrics.action_type_accuracy == pytest.approx(1 / 3)
    assert metrics.exact_target_match_rate == pytest.approx(1 / 3)


def test_generation_metrics_count_malformed_json() -> None:
    """非 JSON 文本必须进入 json_error 混淆项。"""

    metrics = evaluate_sft_generations(["not json"], [make_sample()])
    assert metrics.json_parse_rate == 0.0
    assert metrics.action_validation_rate == 0.0
    assert metrics.action_type_confusion["Stop"]["<json_error>"] == 1

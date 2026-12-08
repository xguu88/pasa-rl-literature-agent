"""验证真实模板路径使用的 token 长度统计字段。"""

from src.training.sft_tokenization import audit_token_lengths
from tests.fake_qwen_tokenizer import FakeQwenTokenizer, make_sample


def test_token_length_audit_percentiles_and_thresholds() -> None:
    """长度审计必须覆盖总、prompt、assistant 以及指定阈值。"""

    samples = [make_sample(), make_sample('{"action":"KeywordSearch","query":"x"}')]
    report = audit_token_lengths(FakeQwenTokenizer(), samples)
    assert report["num_samples"] == 2
    for section in ("total_tokens", "prompt_tokens", "assistant_target_tokens"):
        assert set(report[section]) == {"mean", "p50", "p90", "p95", "p99", "max"}
    assert set(report["exceeds"]) == {"2048", "3072", "4096", "6144", "8192"}

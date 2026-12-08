"""验证 assistant-only labels 精确覆盖 Action 与模板 EOS。"""

import pytest

from src.training.sft_tokenization import audit_assistant_masks, tokenize_sft_example
from tests.fake_qwen_tokenizer import FakeQwenTokenizer, make_sample


def test_only_assistant_span_is_supervised() -> None:
    """system/user token 必须为 -100，监督解码不得包含输入上下文。"""

    tokenizer = FakeQwenTokenizer()
    sample = make_sample()
    encoded = tokenize_sft_example(tokenizer, sample)
    assert all(label == -100 for label in encoded.labels[: encoded.prompt_tokens])
    assert len(encoded.labels) == len(encoded.input_ids)
    assert encoded.assistant_tokens > 0
    assert any(label != -100 for label in encoded.labels)
    supervised = tokenizer.decode(
        [label for label in encoded.labels if label != -100], skip_special_tokens=False
    )
    assert supervised.startswith(sample["messages"][2]["content"])
    assert supervised.endswith("</assistant>¤")
    assert "visible state" not in supervised
    assert "只输出 JSON" not in supervised
    assert sample["messages"][2]["content"] in supervised
    assert tokenizer.last_enable_thinking is False


def test_mask_audit_reports_supervised_ratio() -> None:
    """mask audit 应输出监督比例与可人工核验的解码样本。"""

    report = audit_assistant_masks(FakeQwenTokenizer(), [make_sample()], sample_count=20)
    assert 0.0 < report["supervised_ratio"] < 1.0
    assert report["supervised_tokens"] + report["masked_tokens"] == report["total_tokens"]
    assert len(report["decoded_samples"]) == 1


class PrefixMismatchTokenizer(FakeQwenTokenizer):
    """故意破坏 prompt 编码，用于验证明确的 prefix mismatch 错误。"""

    def __call__(self, text, *, add_special_tokens, return_attention_mask):
        """只在 generation prompt 文本编码时替换首 token。"""

        encoded = super().__call__(
            text,
            add_special_tokens=add_special_tokens,
            return_attention_mask=return_attention_mask,
        )
        if text.endswith("<assistant>"):
            encoded["input_ids"][0] += 1
        return encoded


def test_prefix_mismatch_has_explicit_error() -> None:
    """模板前缀不一致时必须给出约定错误，不得产生错误 mask。"""

    with pytest.raises(ValueError, match="assistant prefix 与完整序列不匹配"):
        tokenize_sft_example(PrefixMismatchTokenizer(), make_sample())

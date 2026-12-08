"""验证 chat template 边界、EOS、metadata 隔离和 non-thinking 行为。"""

from src.training.sft_tokenization import apply_qwen_chat_template, chat_template_kwargs
from tests.fake_qwen_tokenizer import FakeQwenTokenizer, make_sample


def test_chat_template_has_all_boundaries_and_eos() -> None:
    """完整模板必须保留 system/user/assistant 边界以及 assistant EOS。"""

    tokenizer = FakeQwenTokenizer()
    sample = make_sample()
    rendered = apply_qwen_chat_template(
        tokenizer, sample["messages"], tokenize=False, add_generation_prompt=False
    )
    assert "<system>" in rendered
    assert "<user>" in rendered
    assert "<assistant>" in rendered
    assert rendered.endswith("</assistant>¤")
    assert "secret-debug-value" not in rendered
    assert tokenizer.last_enable_thinking is False


def test_non_thinking_argument_only_when_template_supports_it() -> None:
    """不向没有开关的 template 虚构 enable_thinking 参数。"""

    tokenizer = FakeQwenTokenizer()
    kwargs, mode = chat_template_kwargs(tokenizer)
    assert kwargs == {"enable_thinking": False}
    assert mode == "template_enable_thinking_false"
    tokenizer.chat_template = "plain-template"
    kwargs, mode = chat_template_kwargs(tokenizer)
    assert kwargs == {}
    assert mode == "template_has_no_thinking_switch"

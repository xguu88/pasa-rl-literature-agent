"""为默认单元测试提供完全离线、边界明确的伪 chat tokenizer。"""


class FakeQwenTokenizer:
    """使用字符编码模拟 chat template，便于精确审计 assistant span。"""

    chat_template = "{% if enable_thinking %}thinking{% endif %}"
    pad_token_id = 0
    eos_token_id = ord("¤")

    def __init__(self) -> None:
        """记录最近一次模板参数，验证 non-thinking 配置。"""

        self.last_enable_thinking = None

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize,
        add_generation_prompt,
        enable_thinking=None,
    ):
        """构造可预测的 system/user/assistant 边界和 EOS。"""

        self.last_enable_thinking = enable_thinking
        pieces = []
        for message in messages:
            role = message["role"]
            if role == "assistant":
                pieces.append(f"<assistant>{message['content']}</assistant>¤")
            else:
                pieces.append(f"<{role}>{message['content']}</{role}>")
        if add_generation_prompt:
            pieces.append("<assistant>")
        rendered = "".join(pieces)
        return [ord(character) for character in rendered] if tokenize else rendered

    def decode(self, token_ids, *, skip_special_tokens=False):
        """把字符 token 还原为模板文本。"""

        del skip_special_tokens
        return "".join(chr(token_id) for token_id in token_ids)

    def __call__(
        self,
        text,
        *,
        add_special_tokens,
        return_attention_mask,
    ):
        """模拟显式文本编码接口，不添加模板外特殊 token。"""

        assert add_special_tokens is False
        assert return_attention_mask is False
        return {"input_ids": [ord(character) for character in text]}


def make_sample(action='{"action":"Stop","candidate_ids":[]}'):
    """构造包含 metadata 的标准三消息样本。"""

    return {
        "sample_id": "sample-1",
        "task_id": "task-1",
        "messages": [
            {"role": "system", "content": "只输出 JSON"},
            {"role": "user", "content": "visible state"},
            {"role": "assistant", "content": action},
        ],
        "metadata": {"must_not_enter_template": "secret-debug-value"},
    }

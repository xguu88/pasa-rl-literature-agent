"""验证 SFT collator 的三种右侧 padding 值。"""

import torch

from src.training.sft_collator import SFTDataCollator


def test_collator_pads_inputs_attention_and_labels() -> None:
    """input、attention、label 分别使用 pad id、0、-100。"""

    collator = SFTDataCollator(pad_token_id=99)
    batch = collator(
        [
            {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 2]},
            {"input_ids": [3], "attention_mask": [1], "labels": [3]},
        ]
    )
    assert torch.equal(batch["input_ids"], torch.tensor([[1, 2], [3, 99]]))
    assert torch.equal(batch["attention_mask"], torch.tensor([[1, 1], [1, 0]]))
    assert torch.equal(batch["labels"], torch.tensor([[-100, 2], [3, -100]]))

"""测试确定性 PairScorer 与本地 CrossEncoder 的离线安全边界。"""

import numpy as np
import pytest

from src.retrieval.sentence_transformer_cross_encoder import (
    SentenceTransformerCrossEncoderScorer,
)
from src.retrieval.testing import DeterministicPairScorer


def test_deterministic_pair_scorer_is_repeatable() -> None:
    """固定文本对必须跨调用返回完全相同的一维分数。"""

    pairs = [("q", "a"), ("q", "b"), ("q", "unknown")]
    scorer = DeterministicPairScorer({("q", "a"): 2.0, ("q", "b"): -1.0})
    first = scorer.score_pairs(pairs)
    assert np.array_equal(first, scorer.score_pairs(pairs))
    assert first.tolist() == [2.0, -1.0, 0.0]


def test_cross_encoder_missing_local_model_fails_before_any_download() -> None:
    """不存在的本地目录必须立即失败，不允许转向模型仓库。"""

    missing = "tests/fixtures/definitely-missing-cross-encoder-model"
    with pytest.raises(FileNotFoundError):
        SentenceTransformerCrossEncoderScorer(missing, allow_remote=False)
    with pytest.raises(ValueError, match="禁止"):
        SentenceTransformerCrossEncoderScorer("tests/fixtures", allow_remote=True)

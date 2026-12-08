"""测试 Action JSON 提取、构造、错误分类和严格语义校验。"""

import pytest

from src.agent.actions import ActionType, CitationDirection
from src.agent.exceptions import (
    ActionParseError,
    InvalidActionError,
    MissingActionArgumentError,
)
from src.agent.parser import parse_action


def test_parse_valid_semantic_search() -> None:
    """正常 JSON 应构造 SemanticSearch。"""

    action = parse_action(
        '{"action":"SemanticSearch","query":"LLM scientific retrieval","top_k":10}'
    )
    assert action.action is ActionType.SEMANTIC_SEARCH
    assert action.query == "LLM scientific retrieval"
    assert action.top_k == 10


def test_parse_markdown_json_block() -> None:
    """允许 JSON 被 markdown 代码围栏包裹。"""

    action = parse_action('```json\n{"action":"ReadPaper","paper_id":"p1"}\n```')
    assert action.action is ActionType.READ_PAPER


def test_parse_json_with_surrounding_language() -> None:
    """允许 JSON 前后存在少量自然语言。"""

    action = parse_action('下一步执行： {"action":"Stop","candidate_ids":["p1"]} 完成。')
    assert action.candidate_ids == ["p1"]


def test_malformed_json_is_parse_error() -> None:
    """JSON 语法无法解析时应与动作非法区分。"""

    with pytest.raises(ActionParseError):
        parse_action('{"action":"Stop"')


def test_unknown_action_is_invalid_action() -> None:
    """未知 action 是语义错误而非 JSON 语法错误。"""

    with pytest.raises(InvalidActionError):
        parse_action('{"action":"Search"}')


def test_missing_query_is_missing_argument() -> None:
    """缺少必填 query 应保留缺参异常类型。"""

    with pytest.raises(MissingActionArgumentError):
        parse_action('{"action":"KeywordSearch"}')


@pytest.mark.parametrize("direction", ["both", "reference", "", 1])
def test_invalid_citation_direction(direction: object) -> None:
    """direction 只允许 references 或 citations 字符串。"""

    text = f'{{"action":"ExpandCitation","paper_id":"p1","direction":{direction!r}}}'
    if isinstance(direction, str):
        text = text.replace(repr(direction), f'"{direction}"')
    with pytest.raises(InvalidActionError):
        parse_action(text)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, "10"])
def test_invalid_top_k(top_k: object) -> None:
    """top_k 必须是严格的大于零整数。"""

    import json

    text = json.dumps({"action": "SemanticSearch", "query": "q", "top_k": top_k})
    with pytest.raises(InvalidActionError):
        parse_action(text)


def test_empty_query_is_invalid() -> None:
    """空白 query 不得被偷偷修复。"""

    with pytest.raises(InvalidActionError):
        parse_action('{"action":"RewriteQuery","query":"   "}')


def test_rerank_empty_candidates_is_invalid() -> None:
    """Rerank 空候选列表必须拒绝。"""

    with pytest.raises(InvalidActionError):
        parse_action('{"action":"Rerank","candidate_ids":[]}')


def test_unrelated_field_is_invalid() -> None:
    """即使无关字段值为 null，也不能出现在动作 JSON 中。"""

    with pytest.raises(InvalidActionError):
        parse_action('{"action":"ReadPaper","paper_id":"p1","query":null}')


def test_valid_citation_direction_becomes_enum() -> None:
    """合法方向应转换为 CitationDirection。"""

    action = parse_action(
        '{"action":"ExpandCitation","paper_id":"p1","direction":"citations"}'
    )
    assert action.direction is CitationDirection.CITATIONS


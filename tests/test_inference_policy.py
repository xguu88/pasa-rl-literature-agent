"""验证 fake inference policy 的合法动作序列。"""

from src.agent.actions import ActionType
from src.agent.state import AgentState
from src.inference.policy import FakeAgentPolicy


def test_fake_policy_emits_semantic_keyword_stop() -> None:
    policy = FakeAgentPolicy()
    actions = []
    for step in range(3):
        state = AgentState("t", "query", "query", step=step)
        decision = policy.generate_action(state, [])
        assert decision.parsed_valid
        actions.append(decision.action.action)
    assert actions == [
        ActionType.SEMANTIC_SEARCH,
        ActionType.KEYWORD_SEARCH,
        ActionType.STOP,
    ]

"""验证在线 inference 不伪造 success，且 Stop 真正终止。"""

from src.inference.policy import FakeAgentPolicy
from src.inference.runner import InferenceRunner


def test_online_runner_returns_trace_without_benchmark_success(
    fixture_environment,
) -> None:
    result = InferenceRunner(
        fixture_environment, FakeAgentPolicy(), model_name="ppo", max_steps=4
    ).run_query("BM25 lexical keyword document ranking")
    assert result.benchmark_success is None
    assert result.terminated
    assert [step.action["action"] for step in result.trajectory] == [
        "SemanticSearch",
        "KeywordSearch",
        "Stop",
    ]
    assert result.metrics["steps"] == 3
    assert result.final_candidates
    assert result.trajectory[-1].observation["message"] == "agent stopped"
    assert "success" not in result.trajectory[-1].observation["events"]


def test_runner_respects_truncation_limit(fixture_environment) -> None:
    result = InferenceRunner(
        fixture_environment, FakeAgentPolicy(), model_name="base", max_steps=1
    ).run_query("graph retrieval")
    assert len(result.trajectory) == 1
    assert not result.terminated

"""与训练器解耦的 Literature Retrieval Agent 推理层。"""

from src.inference.policy import AgentPolicy, FakeAgentPolicy, QwenAgentPolicy
from src.inference.runner import InferenceRunner

__all__ = ["AgentPolicy", "FakeAgentPolicy", "InferenceRunner", "QwenAgentPolicy"]

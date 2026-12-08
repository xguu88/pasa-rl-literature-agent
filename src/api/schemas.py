"""Literature Agent HTTP request/response schemas。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class AgentRunRequest(BaseModel):
    """在线 inference 请求；不接受 qrels 或 reward 字段。"""

    query: str = Field(min_length=1, max_length=4000)
    model: Literal["base", "sft", "ppo"] = "base"
    max_steps: int = Field(default=4, ge=1, le=20)


class AgentRunResponse(BaseModel):
    """在线结果的 success 必须为 null，避免伪造 benchmark truth。"""

    query: str
    model: str
    mode: str
    success: None = None
    terminated: bool
    trajectory: list[dict[str, Any]]
    final_candidates: list[dict[str, Any]]
    metrics: dict[str, int | float | None]
    latency_ms: float
    query_plan: dict[str, Any] | None = None
    query_plan_diagnostics: dict[str, Any] | None = None
    result_groups: list[dict[str, Any]] | None = None
    cost_metrics: dict[str, int | float | None] | None = None


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    model_mode: str
    retrieval_mode: str | None = None
    base_model_loaded: bool | None = None
    serper_configured: bool | None = None
    academic_backends: dict[str, bool] | None = None

"""FastAPI mock health/models/agent 端到端测试。"""

from fastapi.testclient import TestClient

from src.api.app import create_app


def test_health_and_mock_agent_run(monkeypatch) -> None:
    monkeypatch.setenv("AGENT_MODEL_MODE", "mock")
    monkeypatch.delenv("BASE_MODEL_PATH", raising=False)
    monkeypatch.delenv("SERPER_API_KEY", raising=False)

    client = TestClient(create_app())

    health = client.get("/api/health")
    assert health.status_code == 200

    body = health.json()
    assert body["status"] == "ok"
    assert body["model_mode"] == "mock"

    response = client.post(
        "/api/agent/run",
        json={"query": "proximal policy optimization", "model": "ppo", "max_steps": 4},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["success"] is None
    assert payload["terminated"] is True
    assert len(payload["trajectory"]) == 3
    assert payload["final_candidates"]
    assert "recall" not in payload["metrics"] and "mrr" not in payload["metrics"]
    assert all(
        "success" not in step["observation"]["events"] for step in payload["trajectory"]
    )


def test_agent_request_rejects_empty_query() -> None:
    response = TestClient(create_app()).post(
        "/api/agent/run", json={"query": "", "model": "ppo", "max_steps": 4}
    )
    assert response.status_code == 422

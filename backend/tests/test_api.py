"""FastAPI endpoint tests for NEXUS Studio."""

from fastapi.testclient import TestClient

from api.main import app


def test_health_models_and_metrics_endpoints() -> None:
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    models = client.get("/api/models")
    assert models.status_code == 200
    ids = {m["id"] for m in models.json()["models"]}
    assert ids == {"instruct", "nexus-gpt"}

    metrics = client.get("/api/metrics")
    assert metrics.status_code == 200
    body = metrics.json()
    assert "system" in body and "cpu_percent" in body["system"]

from fastapi.testclient import TestClient


def test_health_route_reports_milvus_connection(monkeypatch):
    from app.main import app
    from app.routes import health

    monkeypatch.setattr(health.vector_store, "health_check", lambda: True)

    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["milvus_connected"] is True
    assert "qdrant_connected" not in response.json()

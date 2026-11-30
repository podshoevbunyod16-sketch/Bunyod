"""Integration tests for FastAPI health endpoint."""

from __future__ import annotations

from fastapi.testclient import TestClient

from modelforge import __version__


def test_health_endpoints_return_200(api_client: TestClient) -> None:
    """Both /health and /api/v1/health return HTTP 200 with metadata."""
    for endpoint in ("/health", "/api/v1/health"):
        response = api_client.get(endpoint)
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["service"] == "modelforge"
        assert body["version"] == __version__
        assert body["environment"] == "test"

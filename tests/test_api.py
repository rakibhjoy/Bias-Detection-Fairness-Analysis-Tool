"""
API Integration Tests
=====================
Tests for the FastAPI REST API endpoints.

Run: pytest tests/test_api.py -v
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


client = TestClient(app)


class TestHealthEndpoints:
    """Tests for health check endpoints."""

    def test_root(self):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "version" in data

    def test_health(self):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "models_loaded" in data


class TestAuthEndpoints:
    """Tests for authentication endpoints."""

    def test_register(self):
        response = client.post("/api/v1/auth/register", json={
            "username": "testuser",
            "email": "test@example.com",
            "password": "testpass123",
            "full_name": "Test User",
        })
        assert response.status_code == 200
        data = response.json()
        assert data["username"] == "testuser"

    def test_login(self):
        # Register first
        client.post("/api/v1/auth/register", json={
            "username": "loginuser",
            "email": "login@example.com",
            "password": "testpass123",
        })
        # Login
        response = client.post("/api/v1/auth/login", json={
            "username": "loginuser",
            "password": "testpass123",
        })
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data

    def test_login_invalid(self):
        response = client.post("/api/v1/auth/login", json={
            "username": "nonexistent",
            "password": "wrong",
        })
        assert response.status_code == 401


class TestAnalysisEndpoints:
    """Tests for bias analysis endpoints."""

    def test_analyze_biased_text(self):
        response = client.post("/api/v1/analyze", json={
            "text": "Women are too emotional for leadership positions.",
            "threshold": 0.3,
        })
        assert response.status_code == 200
        data = response.json()
        assert data["bias_score"] > 0
        assert len(data["biases"]) > 0
        assert data["word_count"] > 0

    def test_analyze_neutral_text(self):
        response = client.post("/api/v1/analyze", json={
            "text": "Everyone deserves equal opportunities.",
        })
        assert response.status_code == 200
        data = response.json()
        assert data["bias_score"] == 0.0

    def test_analyze_with_bias_types(self):
        response = client.post("/api/v1/analyze", json={
            "text": "The senile woman is too emotional.",
            "bias_types": ["gender"],
        })
        assert response.status_code == 200
        data = response.json()
        for bias in data["biases"]:
            assert bias["bias_type"] == "gender"

    def test_batch_analysis(self):
        response = client.post("/api/v1/analyze/batch", json={
            "texts": [
                "Women are emotional.",
                "Everyone is equal.",
                "Old people are senile.",
            ],
        })
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 3


class TestMetricsEndpoints:
    """Tests for fairness metrics endpoints."""

    def test_compute_metrics(self):
        response = client.post("/api/v1/metrics", json={
            "text": "Women are too emotional for leadership.",
        })
        assert response.status_code == 200
        data = response.json()
        assert "demographic_parity" in data
        assert "equalized_odds" in data
        assert "overall_fairness_grade" in data
        assert data["overall_fairness_grade"] in ["A", "B", "C", "D", "F"]


class TestMitigationEndpoints:
    """Tests for bias mitigation endpoints."""

    def test_mitigate(self):
        response = client.post("/api/v1/mitigate", json={
            "text": "The chairman met the fireman.",
            "auto_rewrite": True,
        })
        assert response.status_code == 200
        data = response.json()
        assert "rewritten_text" in data
        assert "suggestions" in data
        assert len(data["suggestions"]) > 0

    def test_mitigate_neutral(self):
        response = client.post("/api/v1/mitigate", json={
            "text": "Everyone is welcome here.",
        })
        assert response.status_code == 200
        data = response.json()
        assert len(data["suggestions"]) == 0


class TestComparisonEndpoints:
    """Tests for model comparison endpoints."""

    def test_compare_models(self):
        response = client.post("/api/v1/compare", json={
            "model_outputs": {
                "Biased": "Women are emotional and bossy.",
                "Fair": "People can express emotions in different ways.",
            },
        })
        assert response.status_code == 200
        data = response.json()
        assert "leaderboard" in data
        assert len(data["leaderboard"]) == 2
        assert data["best_model"] is not None


class TestReportEndpoints:
    """Tests for report generation endpoints."""

    def test_generate_report(self):
        response = client.post("/api/v1/report/generate", json={
            "text": "Women are too emotional for leadership.",
            "format": "txt",
            "title": "Test Report",
        })
        assert response.status_code == 200
        data = response.json()
        assert "filepath" in data


class TestDatasetEndpoints:
    """Tests for dataset endpoints."""

    def test_dataset_stats(self):
        response = client.get("/api/v1/dataset/stats")
        assert response.status_code == 200
        data = response.json()
        assert "total_entries" in data


class TestHistoryEndpoint:
    """Tests for analysis history."""

    def test_get_history(self):
        # Run an analysis first
        client.post("/api/v1/analyze", json={
            "text": "Test text for history.",
        })
        response = client.get("/api/v1/history")
        assert response.status_code == 200


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

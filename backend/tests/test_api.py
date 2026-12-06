"""API tests that need no keys and make no network calls."""

import os
import sys
from pathlib import Path

# Empty keys before the app loads: load_dotenv() never overrides set variables,
# so a local .env is ignored and no request reaches Gemini or Groq.
os.environ["GOOGLE_API_KEY"] = ""
os.environ["GROQ_API_KEY"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402

client = TestClient(app)

GESTURE = {"gesture": "OPEN_PALM", "confidence": 0.9, "stable": True, "timestamp": 0}


def test_root_responds():
    res = client.get("/")
    assert res.status_code == 200
    assert "message" in res.json()


def test_interpret_rejects_a_malformed_event():
    res = client.post("/api/agent/interpret", json={"gesture": "OPEN_PALM"})
    assert res.status_code == 422


def test_interpret_reports_a_missing_key():
    res = client.post("/api/agent/interpret", json=GESTURE)
    assert res.status_code == 500
    assert "missing" in res.json()["detail"].lower()


def test_observe_fails_cleanly_without_a_key():
    res = client.post("/api/agent/observe", json={"duration": 1.0, "observations": ["hand raised"]})
    assert res.status_code == 500

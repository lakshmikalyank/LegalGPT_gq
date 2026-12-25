"""
tests/test_streams.py

Coverage for the streaming NDJSON endpoints (problem solver and drafting):
event framing, terminal events, persistence, and CSRF JSON error shape.

The LLM is mocked — no Ollama dependency in tests.
"""

import json
from unittest.mock import MagicMock

import pytest

from app.models import ProblemSolve, db


def _register_and_login(client):
    client.post(
        "/register",
        data={
            "username": "streamuser",
            "email": "stream@example.com",
            "password": "password123",
            "confirm_password": "password123",
        },
    )
    client.post("/login", data={"username": "streamuser", "password": "password123"})


def _ndjson_lines(response):
    """Decode an NDJSON response into a list of event dicts."""
    events = []
    for raw in response.response:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        for line in raw.split("\n"):
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


# ---------------------------------------------------------------------------
# Problem solver: /problem-solver/solve/stream
# ---------------------------------------------------------------------------

def test_problem_stream_success(auth_client, app, monkeypatch):
    def fake_stream(**kwargs):
        yield ("token", '{"needs_more')
        yield ("token", '": false}')
        yield ("done", {
            "needs_more_info": False,
            "situation_overview": "A deposit dispute.",
            "applicable_laws": [],
            "recommended_steps": [],
            "checklist": [],
            "evidence_needed": [],
            "escalation": "Consult an advocate.",
            "disclaimer": "Not legal advice.",
        })

    monkeypatch.setattr("app.routes.problem.problem_service.stream_solve", fake_stream)

    response = auth_client.post(
        "/problem-solver/solve/stream",
        data=json.dumps({"category": "consumer", "description": "x" * 80}),
        content_type="application/json",
    )
    assert response.status_code == 200
    assert response.mimetype == "application/x-ndjson"

    events = _ndjson_lines(response)
    assert [e["event"] for e in events] == ["start", "token", "token", "done"]

    done = events[-1]
    assert done["result"]["situation_overview"] == "A deposit dispute."
    assert done["solve_id"] is not None

    with app.app_context():
        record = db.session.get(ProblemSolve, done["solve_id"])
        assert record is not None
        assert record.category == "consumer"
        assert "deposit dispute" in json.loads(record.result_json)["situation_overview"]


def test_problem_stream_llm_error_no_history_row(auth_client, app, monkeypatch):
    def failing_stream(**kwargs):
        yield ("token", "partial")
        yield ("error", "Ollama is not running.")

    monkeypatch.setattr("app.routes.problem.problem_service.stream_solve", failing_stream)

    response = auth_client.post(
        "/problem-solver/solve/stream",
        data=json.dumps({"category": "consumer", "description": "x" * 80}),
        content_type="application/json",
    )
    events = _ndjson_lines(response)
    assert events[-1]["event"] == "error"
    assert events[-1]["message"] == "Ollama is not running."

    with app.app_context():
        assert ProblemSolve.query.count() == 0


def test_problem_stream_validation_errors(auth_client):
    response = auth_client.post(
        "/problem-solver/solve/stream",
        data=json.dumps({"category": "nope", "description": "x" * 80}),
        content_type="application/json",
    )
    assert response.status_code == 400
    assert response.get_json()["success"] is False

    short = auth_client.post(
        "/problem-solver/solve/stream",
        data=json.dumps({"category": "consumer", "description": "too short"}),
        content_type="application/json",
    )
    assert short.status_code == 400


# ---------------------------------------------------------------------------
# Drafting: /generate/<type>/draft/stream
# ---------------------------------------------------------------------------

def test_draft_stream_success(auth_client, monkeypatch):
    def fake_stream(document_type, data):
        yield ("token", "RENTAL AGREEMENT\n")
        yield ("token", "1. Parties ...")
        yield ("done", "RENTAL AGREEMENT\n1. Parties ...")

    monkeypatch.setattr("app.routes.legal.draft_service.stream_draft", fake_stream)

    response = auth_client.post(
        "/generate/rental_agreement/draft/stream",
        data=json.dumps({
            "landlord_name": "Ramesh Kumar",
            "tenant_name": "Anita Sharma",
            "property_address": "Flat 302, Pune",
            "monthly_rent": "Rs 18,000",
        }),
        content_type="application/json",
    )
    assert response.status_code == 200
    assert response.mimetype == "application/x-ndjson"

    events = _ndjson_lines(response)
    assert [e["event"] for e in events] == ["start", "token", "token", "done"]
    assert events[-1]["draft"].startswith("RENTAL AGREEMENT")


def test_draft_stream_missing_required_fields(auth_client):
    response = auth_client.post(
        "/generate/rental_agreement/draft/stream",
        data=json.dumps({"landlord_name": "Ramesh Kumar"}),
        content_type="application/json",
    )
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["success"] is False
    assert "tenant_name" in payload["missing"]


def test_draft_stream_unknown_type(auth_client):
    response = auth_client.post(
        "/generate/not-a-type/draft/stream",
        data=json.dumps({}),
        content_type="application/json",
    )
    assert response.status_code == 400
    assert response.get_json()["success"] is False


# ---------------------------------------------------------------------------
# CSRF failures on AJAX endpoints must be structured JSON, not HTML
# ---------------------------------------------------------------------------

@pytest.fixture
def csrf_app(tmp_path):
    from config import Config
    from app import create_app

    class TestConfig(Config):
        TESTING = True
        SEED_ADVOCATES_ON_STARTUP = False
        WTF_CSRF_ENABLED = True
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{tmp_path / 'csrf-stream.db'}"
        UPLOAD_FOLDER = str(tmp_path / "uploads")
        GENERATED_FOLDER = str(tmp_path / "generated")
        CHROMA_DB_DIR = str(tmp_path / "chroma")

    application = create_app(TestConfig)
    application.config["SERVER_NAME"] = "localhost"
    yield application


@pytest.fixture
def csrf_client(csrf_app):
    return csrf_app.test_client()


def test_problem_stream_without_csrf_token_returns_json_message(csrf_app, csrf_client, monkeypatch):
    _register_and_login(csrf_client)

    monkeypatch.setattr(
        "app.routes.problem.problem_service.stream_solve",
        MagicMock(return_value=iter([("done", {"situation_overview": "x"})])),
    )

    response = csrf_client.post(
        "/problem-solver/solve/stream",
        data=json.dumps({"category": "consumer", "description": "x" * 80}),
        content_type="application/json",
    )
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["success"] is False
    assert "refresh" in payload["message"].lower()

"""
tests/test_csrf.py

Browser-configuration regression tests.

Every other test module runs with WTF_CSRF_ENABLED=False (fast, token-free
requests), which is NOT how the real application behaves: production has
Flask-WTF CSRF protection turned on, so a missing/invalid token breaks the
request in the browser while all other tests still pass.

These tests enable CSRF exactly like the real app and verify the two ways
the frontend sends tokens:
  1. hidden input in classic HTML forms   (login, register, profile, ...)
  2. X-CSRFToken header patched onto fetch() by main.js
"""

import re

import pytest

from config import Config


@pytest.fixture
def csrf_app(tmp_path):
    """An app with CSRF ENABLED (mirroring production), isolated storage."""
    from app import create_app

    class CsrfConfig(Config):
        TESTING = True
        SEED_ADVOCATES_ON_STARTUP = False
        WTF_CSRF_ENABLED = True
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{tmp_path / 'csrf.db'}"
        UPLOAD_FOLDER = str(tmp_path / "uploads")
        GENERATED_FOLDER = str(tmp_path / "generated")
        CHROMA_DB_DIR = str(tmp_path / "chroma")

    application = create_app(CsrfConfig)
    application.config["SERVER_NAME"] = "localhost"
    yield application


@pytest.fixture
def csrf_client(csrf_app):
    return csrf_app.test_client()


def _hidden_token(html_text):
    m = re.search(r'name="csrf_token"\s+value="([^"]+)"', html_text)
    return m.group(1) if m else None


def _meta_token(html_text):
    m = re.search(r'<meta name="csrf-token" content="([^"]+)"', html_text)
    return m.group(1) if m else None


def _register_with_token(client, username="csrfuser", email="csrf@example.com"):
    page = client.get("/register")
    token = _hidden_token(page.get_data(as_text=True))
    assert token, "register page must render a hidden csrf_token input"
    return client.post(
        "/register",
        data={
            "username": username,
            "email": email,
            "password": "password123",
            "confirm_password": "password123",
            "csrf_token": token,
        },
    )


# ---------------------------------------------------------------------------
# Form-based flows (hidden input)
# ---------------------------------------------------------------------------

def test_form_post_without_token_is_rejected(csrf_client):
    response = csrf_client.post(
        "/register",
        data={
            "username": "noToken",
            "email": "no@example.com",
            "password": "password123",
            "confirm_password": "password123",
        },
    )
    assert response.status_code == 400  # CSRFProtect blocks it


def test_register_and_login_with_hidden_token_work(csrf_client):
    r = _register_with_token(csrf_client)
    assert r.status_code == 302

    page = csrf_client.get("/login")
    token = _hidden_token(page.get_data(as_text=True))
    assert token, "login page must render a hidden csrf_token input"

    r = csrf_client.post(
        "/login",
        data={"username": "csrfuser", "password": "password123", "csrf_token": token},
    )
    assert r.status_code == 302
    assert csrf_client.get("/dashboard").status_code == 200


def test_login_with_stale_or_forged_token_is_rejected(csrf_client):
    _register_with_token(csrf_client)
    response = csrf_client.post(
        "/login",
        data={"username": "csrfuser", "password": "password123", "csrf_token": "bogus"},
    )
    assert response.status_code == 400


# ---------------------------------------------------------------------------
# fetch()-style flows (X-CSRFToken header, as main.js sends)
# ---------------------------------------------------------------------------

def _login_via_form(client):
    _register_with_token(client)
    page = client.get("/login")
    token = _hidden_token(page.get_data(as_text=True))
    client.post(
        "/login",
        data={"username": "csrfuser", "password": "password123", "csrf_token": token},
    )
    page = client.get("/dashboard")
    meta = _meta_token(page.get_data(as_text=True))
    assert meta, "logged-in pages must expose <meta name='csrf-token'> for main.js"
    return meta


def test_json_fetch_without_header_is_rejected(csrf_client):
    _login_via_form(csrf_client)
    response = csrf_client.post(
        "/chat/ask", json={"question": "hi?", "document_id": None}
    )
    assert response.status_code == 400  # no X-CSRFToken header


def test_json_fetch_with_header_reaches_the_view(csrf_client, monkeypatch):
    meta = _login_via_form(csrf_client)

    from app.services import rag_service

    monkeypatch.setattr(
        rag_service,
        "answer_question",
        lambda **kwargs: {"answer": "Rent is Rs. 10,000.", "sources": []},
    )

    response = csrf_client.post(
        "/chat/ask",
        json={"question": "What is the rent?", "document_id": None},
        headers={"X-CSRFToken": meta},
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["success"] is True
    assert "Rs. 10,000" in payload["answer"]


def test_problem_solver_post_with_header_reaches_the_view(csrf_client, monkeypatch):
    meta = _login_via_form(csrf_client)

    from app.services import problem_service

    monkeypatch.setattr(
        problem_service,
        "solve",
        lambda **kwargs: {
            "category_label": "Property",
            "situation_overview": "overview",
            "applicable_laws": [],
            "recommended_steps": [
                {"action": "Send a written notice", "timeline": "within 15 days", "detail": "d"}
            ],
            "checklist": [],
            "evidence_needed": [],
            "escalation": "escalate",
            "verified_links": [],
            "links_verified_on": "",
            "disclaimer": "informational only",
        },
    )

    response = csrf_client.post(
        "/problem-solver/solve",
        json={
            "category": "property",
            "description": "My landlord refuses to return the deposit after I vacated.",
        },
        headers={"X-CSRFToken": meta},
    )
    assert response.status_code == 200
    assert response.get_json()["success"] is True


def test_admin_mutation_with_header_works_without_header_403_or_400(csrf_client, csrf_app):
    from app import db
    from app.models import User

    meta = _login_via_form(csrf_client)  # first user -> admin

    # IMPORTANT: create the target inside the SAME app the client talks to.
    # (Using the other `app` fixture here would write to a different database
    # and the id would resolve to the admin themself -> self-target 400.)
    with csrf_app.app_context():
        db.session.add(
            User(username="target", email="t@example.com", password_hash="x",
                 is_admin=False, active=True)
        )
        db.session.commit()
        target_id = User.query.filter_by(username="target").first().id

    # Without the header -> CSRF rejection (400).
    denied = csrf_client.post(f"/admin/users/{target_id}/toggle-status")
    assert denied.status_code == 400
    assert "csrf" in denied.get_data(as_text=True).lower()

    # With the header -> the admin view runs.
    allowed = csrf_client.post(
        f"/admin/users/{target_id}/toggle-status", headers={"X-CSRFToken": meta}
    )
    assert allowed.status_code == 200
    assert allowed.get_json()["active"] is False

    with csrf_app.app_context():
        assert db.session.get(User, target_id).active is False

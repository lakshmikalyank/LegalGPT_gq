"""
tests/conftest.py

Shared pytest fixtures: a fresh, isolated test app per test (temp
SQLite DB, temp upload/generated/chroma folders, CSRF disabled), a
test client, and a client pre-authenticated with a registered user.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import Config


@pytest.fixture
def app(tmp_path, monkeypatch):
    """A fresh app instance per test, backed by an isolated temp SQLite DB."""
    from app import create_app
    from app.services import rag_service

    class TestConfig(Config):
        TESTING = True
        SEED_ADVOCATES_ON_STARTUP = False
        WTF_CSRF_ENABLED = False
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{tmp_path / 'test.db'}"
        UPLOAD_FOLDER = str(tmp_path / "uploads")
        GENERATED_FOLDER = str(tmp_path / "generated")
        CHROMA_DB_DIR = str(tmp_path / "chroma")

    # rag_service reads the base Config class directly (not app.config), so
    # redirect its vector-store path and per-test cache to the temp folder
    # too. Without this, tests using rag_service would touch the real
    # chroma_db directory (and a cached store could leak between tests).
    monkeypatch.setattr(rag_service.Config, "CHROMA_DB_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(rag_service, "_vectorstore", None)

    application = create_app(TestConfig)
    application.config["SERVER_NAME"] = "localhost"

    yield application


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def auth_client(client):
    """A test client with a registered and logged-in user."""
    client.post(
        "/register",
        data={
            "username": "testuser",
            "email": "test@example.com",
            "password": "password123",
            "confirm_password": "password123",
        },
    )
    client.post(
        "/login",
        data={"username": "testuser", "password": "password123"},
    )
    return client
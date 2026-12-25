"""
tests/test_email.py

Brevo HTTPS email integration and password-reset workflow coverage.
All network calls are mocked - no real email or API key is used here.
"""

import io
import json
import urllib.error

from app.extensions import db
from app.models import User
from app.services import email_service


class _FakeResponse:
    status = 201

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return b'{"messageId":"test-message-id"}'


def _http_error(code, payload):
    body = json.dumps(payload).encode("utf-8")
    return urllib.error.HTTPError(
        email_service.BREVO_API_URL,
        code,
        "provider error",
        {},
        io.BytesIO(body),
    )


def test_brevo_request_uses_https_api_key_header_and_sender_name(app, monkeypatch):
    monkeypatch.setenv("BREVO_API_KEY", "xkeysib-test-key")
    app.config["MAIL_DEFAULT_SENDER"] = "LegalGPT <verified@example.com>"

    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["request"] = request
        captured["timeout"] = timeout
        return _FakeResponse()

    monkeypatch.setattr(email_service.urllib.request, "urlopen", fake_urlopen)

    with app.app_context():
        ok, message = email_service.send_email_with_attachment(
            "recipient@example.com",
            "Test subject",
            "Test body",
        )

    assert ok is True
    assert message == "Email sent successfully."
    request = captured["request"]
    assert request.full_url == "https://api.brevo.com/v3/smtp/email"
    assert request.get_method() == "POST"
    assert request.get_header("Api-key") == "xkeysib-test-key"
    assert captured["timeout"] == 30

    payload = json.loads(request.data.decode("utf-8"))
    assert payload["sender"] == {
        "name": "LegalGPT",
        "email": "verified@example.com",
    }
    assert payload["to"] == [{"email": "recipient@example.com"}]
    assert payload["subject"] == "Test subject"
    assert payload["textContent"] == "Test body"


def test_brevo_ip_restriction_error_is_actionable_and_redacts_key(app, monkeypatch, caplog):
    api_key = "xkeysib-super-secret-value"
    monkeypatch.setenv("BREVO_API_KEY", api_key)

    def fake_urlopen(request, timeout=None):
        raise _http_error(
            401,
            {
                "message": (
                    "We have detected you are using an unrecognised IP address "
                    "203.0.113.9. Add it at https://app.brevo.com/security/"
                    f"authorised_ips (key {api_key})"
                ),
                "code": "unauthorized",
            },
        )

    monkeypatch.setattr(email_service.urllib.request, "urlopen", fake_urlopen)

    with app.app_context():
        ok, message = email_service.send_email_with_attachment(
            "recipient@example.com", "Subject", "Body"
        )

    assert ok is False
    assert "IP address (203.0.113.9)" in message
    assert "Authorised IPs" in message
    assert api_key not in message
    assert api_key not in caplog.text


def test_brevo_invalid_api_key_has_specific_message(app, monkeypatch):
    monkeypatch.setenv("BREVO_API_KEY", "xkeysib-invalid")

    def fake_urlopen(request, timeout=None):
        raise _http_error(401, {"message": "Key not found", "code": "unauthorized"})

    monkeypatch.setattr(email_service.urllib.request, "urlopen", fake_urlopen)

    with app.app_context():
        ok, message = email_service.send_email_with_attachment(
            "recipient@example.com", "Subject", "Body"
        )

    assert ok is False
    assert "API key" in message
    assert "BREVO_API_KEY" in message


def test_brevo_unverified_sender_error_is_specific(app, monkeypatch):
    monkeypatch.setenv("BREVO_API_KEY", "xkeysib-test-key")

    def fake_urlopen(request, timeout=None):
        raise _http_error(
            400,
            {
                "message": "The sender you have specified is not valid.",
                "code": "invalid_parameter",
            },
        )

    monkeypatch.setattr(email_service.urllib.request, "urlopen", fake_urlopen)

    with app.app_context():
        ok, message = email_service.send_email_with_attachment(
            "recipient@example.com", "Subject", "Body"
        )

    assert ok is False
    assert "sender address" in message
    assert "MAIL_DEFAULT_SENDER" in message


def test_brevo_other_provider_error_reports_status_without_key(app, monkeypatch):
    monkeypatch.setenv("BREVO_API_KEY", "xkeysib-test-key")

    def fake_urlopen(request, timeout=None):
        raise _http_error(
            400,
            {"message": "Invalid email address in 'to' field", "code": "invalid_parameter"},
        )

    monkeypatch.setattr(email_service.urllib.request, "urlopen", fake_urlopen)

    with app.app_context():
        ok, message = email_service.send_email_with_attachment(
            "bad-address", "Subject", "Body"
        )

    assert ok is False
    assert "HTTP 400" in message
    assert "Invalid email address" in message
    assert "xkeysib-test-key" not in message


def test_password_reset_still_sends_through_email_service(client, app, monkeypatch):
    with app.app_context():
        user = User(username="resetuser", email="reset@example.com")
        user.set_password("oldpassword")
        db.session.add(user)
        db.session.commit()

    calls = []

    def fake_send(to_email, subject, body, **kwargs):
        calls.append((to_email, subject, body))
        return True, "Email sent successfully."

    monkeypatch.setattr("app.routes.auth.send_email_with_attachment", fake_send)

    response = client.post(
        "/forgot-password",
        data={"email": "reset@example.com"},
        follow_redirects=False,
    )

    assert response.status_code == 302
    assert len(calls) == 1
    to_email, subject, body = calls[0]
    assert to_email == "reset@example.com"
    assert subject == "LegalGPT - Password Reset"
    assert "/reset-password/" in body

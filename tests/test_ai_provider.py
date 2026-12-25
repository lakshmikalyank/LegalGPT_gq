"""
AI_PROVIDER=groq: every AI feature runs on the shared Groq client and
Ollama is never touched. The Groq SDK client is mocked (no network).
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.models import AnalysisCache, Document, db
from app.services import compare_service, groq_service, rag_service


def _reply(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def _chunks(*texts):
    return iter(
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=t))])
        for t in texts
    )


@pytest.fixture
def groq(monkeypatch):
    groq_service.reset_cached_state()
    monkeypatch.setattr("config.Config.AI_PROVIDER", "groq")
    monkeypatch.setattr("config.Config.GROQ_API_KEY", "k-test")
    monkeypatch.setattr("config.Config.GROQ_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(
        "app.services.rag_service.Ollama",
        MagicMock(side_effect=AssertionError("Ollama must not be constructed")),
    )
    fake = MagicMock()
    fake.with_options.return_value = fake
    monkeypatch.setattr(groq_service, "_get_client", lambda: fake)
    yield fake
    groq_service.reset_cached_state()


def _sent(fake):
    return fake.chat.completions.create.call_args.kwargs


def _document(app):
    with app.app_context():
        doc = Document(user_id=1, filename="a.docx", original_filename="a.docx",
                       file_type="docx", processed=True)
        db.session.add(doc)
        db.session.commit()
        return doc.id


def test_global_switch_enables_chat_and_problem_solver(groq):
    assert groq_service.is_chat_enabled()
    assert groq_service.is_enabled()


def test_draft_blocking_and_streaming(app, groq):
    from app.services import draft_service

    groq.chat.completions.create.return_value = _reply("LEGAL NOTICE\n1. Facts")
    assert draft_service.draft_document("legal_notice", {"subject": "Rent"}).startswith("LEGAL NOTICE")
    assert _sent(groq)["max_tokens"] == 4096
    assert "reasoning_effort" not in _sent(groq)

    groq.chat.completions.create.return_value = _chunks("LEGAL ", "NOTICE")
    events = list(draft_service.stream_draft("legal_notice", {"subject": "Rent"}))
    assert [e[0] for e in events] == ["token", "token", "done"]
    assert events[-1][1] == "LEGAL NOTICE"


def test_draft_stream_error_is_groq_message_without_ollama_hint(app, groq):
    from app.services import draft_service

    groq.chat.completions.create.side_effect = ConnectionError("boom")
    kind, message = list(draft_service.stream_draft("nda", {}))[-1]
    assert kind == "error"
    assert "Groq" in message
    assert "ollama" not in message.lower()


def test_request_too_large_is_explained(app, groq):
    error = Exception("too large")
    error.status_code = 413
    groq.chat.completions.create.side_effect = error
    with pytest.raises(rag_service.OllamaServiceError, match="token limit"):
        compare_service.explain_changes(
            {"total_changes": 1, "changes": [{"type": "added", "before": [], "after": ["x"]}]},
            "a", "b",
        )


def test_comparison_explanation(app, groq):
    groq.chat.completions.create.return_value = _reply(json.dumps({
        "overall": "B adds a clause.",
        "significant_changes": [{"change": "New clause", "significance": "Stricter."}],
        "recommendation": "Check it.",
    }))
    result = compare_service.explain_changes(compare_service.compare_texts("a", "a\nb"), "v1", "v2")
    assert result["overall"] == "B adds a clause."
    assert result["significant_changes"][0]["change"] == "New clause"


def test_analysis_route(app, auth_client, groq, monkeypatch):
    doc_id = _document(app)
    monkeypatch.setattr(rag_service, "_get_all_document_text", lambda *a: "Lease agreement.")
    groq.chat.completions.create.return_value = _reply('{"summary": "A lease."}')
    body = auth_client.post(f"/documents/{doc_id}/analyze", json={"mode": "summary"}).get_json()
    assert body["analysis"]["summary"] == "A lease."
    assert "Lease agreement." in _sent(groq)["messages"][0]["content"]


def test_failed_translation_is_not_cached(app, auth_client, groq, monkeypatch):
    doc_id = _document(app)
    monkeypatch.setattr(rag_service, "_get_all_document_text", lambda *a: "Lease.")
    groq.chat.completions.create.side_effect = [
        _reply('{"summary": "A lease."}'), ConnectionError("rate limited"),
    ]
    request = {"mode": "summary", "language": "hi"}
    body = auth_client.post(f"/documents/{doc_id}/analyze", json=request).get_json()
    assert body["analysis"]["summary"] == "A lease."
    with app.app_context():
        assert AnalysisCache.query.count() == 0

    groq.chat.completions.create.side_effect = [_reply('{"summary": "A lease."}'), _reply("पट्टा")]
    body = auth_client.post(f"/documents/{doc_id}/analyze", json=request).get_json()
    assert body["analysis"]["summary"] == "पट्टा"
    assert _sent(groq)["reasoning_effort"] == "low"
    assert _sent(groq)["max_tokens"] == groq_service.TRANSLATION_MAX_TOKENS
    with app.app_context():
        assert AnalysisCache.query.count() == 1


def test_auto_selected_model_prefers_gpt_oss(monkeypatch, groq):
    monkeypatch.setattr("config.Config.GROQ_MODEL", "")
    groq.models.list.return_value = SimpleNamespace(data=[
        SimpleNamespace(id=i, active=True)
        for i in ("whisper-large-v3", "llama-3.3-70b-versatile", "openai/gpt-oss-120b")
    ])
    assert groq_service.resolve_model(groq) == "openai/gpt-oss-120b"


def test_reset_link_uses_public_base_url(app, client, monkeypatch):
    client.post("/register", data={"username": "resetme", "email": "r@example.com",
                                   "password": "password123", "confirm_password": "password123"})
    app.config["APP_BASE_URL"] = "https://legalgpt.example.com"
    send = MagicMock(return_value=(True, "ok"))
    monkeypatch.setattr("app.routes.auth.send_email_with_attachment", send)
    client.post("/forgot-password", data={"email": "r@example.com"},
                headers={"Host": "attacker.example"})
    assert "https://legalgpt.example.com/reset-password/" in send.call_args.args[2]
    assert "attacker.example" not in send.call_args.args[2]

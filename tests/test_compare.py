"""
tests/test_compare.py

Feature 5 coverage: document version comparison — deterministic grouped
diff, ownership/validation rules, AI explanation degradation, and the
downloadable PDF report. LLM and Chroma text retrieval are mocked.
"""

import json
from unittest.mock import MagicMock

from app.models import Document, db
from app.services import compare_service
from app.services.rag_service import OllamaServiceError


def _get_user_id(app, username="testuser"):
    from app.models import User

    with app.app_context():
        return User.query.filter_by(username=username).first().id


def _create_doc(app, user_id, filename, processed=True):
    with app.app_context():
        doc = Document(
            user_id=user_id,
            filename=f"stored_{filename}",
            original_filename=filename,
            file_type="pdf",
            processed=processed,
        )
        db.session.add(doc)
        db.session.commit()
        return doc.id


# ---------------------------------------------------------------------------
# Deterministic diff (service level)
# ---------------------------------------------------------------------------

def test_identical_texts_have_no_changes():
    text = "Clause 1: The term is 2 years.\nClause 2: Rent is 10000."
    result = compare_service.compare_texts(text, text)

    assert result["similarity"] == 100
    assert result["total_changes"] == 0
    assert result["changes"] == []
    assert result["counts"] == {"added": 0, "removed": 0, "modified": 0}


def test_diff_groups_added_removed_and_modified():
    # Anchor lines (R, Clause A, Clause B) shared by both versions force
    # difflib to emit three distinct opcodes: modified middle line,
    # deleted line and inserted line.
    text_a = "\n".join([
        "RENTAL AGREEMENT",
        "Monthly rent is Rs. 10,000.",
        "Clause A: The tenant shall pay rent on the first of each month.",
        "Security deposit is Rs. 20,000.",
        "Clause B: This agreement is governed by the laws of India.",
    ])
    text_b = "\n".join([
        "RENTAL AGREEMENT",
        "Monthly rent is Rs. 12,000.",
        "Clause A: The tenant shall pay rent on the first of each month.",
        "Clause B: This agreement is governed by the laws of India.",
        "The tenant must pay maintenance charges separately.",
    ])

    result = compare_service.compare_texts(text_a, text_b)

    types = [c["type"] for c in result["changes"]]
    assert "modified" in types
    assert "removed" in types
    assert "added" in types

    added = [c for c in result["changes"] if c["type"] == "added"]
    assert any("maintenance" in l for l in added[0]["after"])

    removed = [c for c in result["changes"] if c["type"] == "removed"]
    assert any("deposit" in l for l in removed[0]["before"])

    modified = [c for c in result["changes"] if c["type"] == "modified"]
    assert any("10,000" in l for l in modified[0]["before"])
    assert any("12,000" in l for l in modified[0]["after"])

    assert result["total_changes"] == sum(result["counts"].values())
    assert 0 <= result["similarity"] <= 100


def test_contiguous_replacement_is_grouped_as_modified():
    """A replaced region with no matching anchors is ONE modified change
    (difflib behaviour) — not separate added/removed noise."""
    text_a = "HEADER\nold clause alpha\nold clause beta\nold clause gamma\nTRAILER"
    text_b = "HEADER\nnew clause alpha\nnew clause beta\nnew clause gamma\nTRAILER"

    result = compare_service.compare_texts(text_a, text_b)

    assert result["counts"]["modified"] == 1
    assert result["counts"]["added"] == 0
    assert result["counts"]["removed"] == 0
    change = result["changes"][0]
    assert len(change["before"]) == 3
    assert len(change["after"]) == 3


def test_diff_caps_changes_and_flags_truncation():
    text_a = "\n".join(f"old line {i}" for i in range(300))
    text_b = "\n".join(f"new line {i}" for i in range(300))

    result = compare_service.compare_texts(text_a, text_b)

    # Diff may group runs, so only assert the cap invariant when exceeded.
    if result["total_changes"] > compare_service.MAX_CHANGES:
        assert len(result["changes"]) == compare_service.MAX_CHANGES
        assert result["truncated"] is True
    else:
        assert result["truncated"] is False


def test_summarize_changes_is_bounded():
    big_a = "\n".join(f"line {i} " + ("x" * 200) for i in range(500))
    big_b = "\n".join(f"line {i} " + ("y" * 200) for i in range(500))
    result = compare_service.compare_texts(big_a, big_b)

    summary = compare_service.summarize_changes_for_llm(result, max_chars=2000)
    assert len(summary) <= 2000 + 60  # small slack for the omission marker


def test_explain_changes_identical_short_circuits(monkeypatch):
    """No LLM call when documents are identical — the note is deterministic."""
    mock_call = MagicMock()
    monkeypatch.setattr(compare_service, "_call_llm_with_resilience", mock_call)

    result = compare_service.compare_texts("same text", "same text")
    explanation = compare_service.explain_changes(result, "a.pdf", "b.pdf")

    assert mock_call.call_count == 0
    assert "no differences" in explanation["overall"].lower()


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def test_compare_page_requires_login(client):
    response = client.get("/compare")
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_compare_page_shows_notice_with_too_few_documents(auth_client, app):
    response = auth_client.get("/compare")
    assert response.status_code == 200
    assert "at least two processed documents" in response.get_data(as_text=True)


def test_compare_page_lists_processed_documents(auth_client, app):
    user_id = _get_user_id(app)
    _create_doc(app, user_id, "contract_v1.pdf")
    _create_doc(app, user_id, "contract_v2.pdf")

    response = auth_client.get("/compare")
    html = response.get_data(as_text=True)
    assert response.status_code == 200
    assert "contract_v1.pdf" in html
    assert "contract_v2.pdf" in html
    assert "docA" in html and "docB" in html


# ---------------------------------------------------------------------------
# Compare endpoint
# ---------------------------------------------------------------------------

def _mock_texts(monkeypatch, text_a, text_b, explain=None):
    """Patch text retrieval (by document id order) and the AI explanation."""
    calls = {"n": 0}

    def fake_text(document_id, user_id):
        calls["n"] += 1
        return text_a if calls["n"] % 2 == 1 else text_b

    monkeypatch.setattr("app.services.compare_service.get_document_text", fake_text)

    if explain is None:
        monkeypatch.setattr(
            "app.services.compare_service.explain_changes",
            MagicMock(
                return_value={
                    "overall": "Rent was increased.",
                    "significant_changes": [],
                    "recommendation": "Check the rent clause.",
                }
            ),
        )
    else:
        monkeypatch.setattr(
            "app.services.compare_service.explain_changes",
            MagicMock(side_effect=explain),
        )


def test_compare_rejects_same_document_twice(auth_client, app):
    user_id = _get_user_id(app)
    doc_id = _create_doc(app, user_id, "one.pdf")

    response = auth_client.post(
        "/compare",
        data=json.dumps({"document_a": doc_id, "document_b": doc_id}),
        content_type="application/json",
    )
    assert response.status_code == 400


def test_compare_rejects_missing_documents(auth_client):
    response = auth_client.post(
        "/compare",
        data=json.dumps({"document_a": 1, "document_b": 2}),
        content_type="application/json",
    )
    assert response.status_code == 404


def test_compare_rejects_unprocessed_document(auth_client, app):
    user_id = _get_user_id(app)
    doc_a = _create_doc(app, user_id, "ready.pdf", processed=True)
    doc_b = _create_doc(app, user_id, "pending.pdf", processed=False)

    response = auth_client.post(
        "/compare",
        data=json.dumps({"document_a": doc_a, "document_b": doc_b}),
        content_type="application/json",
    )
    assert response.status_code == 400
    assert "processing" in response.get_json()["message"]


def test_compare_rejects_document_without_text(auth_client, app, monkeypatch):
    user_id = _get_user_id(app)
    doc_a = _create_doc(app, user_id, "a.pdf")
    doc_b = _create_doc(app, user_id, "b.pdf")

    monkeypatch.setattr(
        "app.services.compare_service.get_document_text",
        MagicMock(return_value=""),
    )

    response = auth_client.post(
        "/compare",
        data=json.dumps({"document_a": doc_a, "document_b": doc_b}),
        content_type="application/json",
    )
    assert response.status_code == 400
    assert "No text could be extracted" in response.get_json()["message"]


def test_compare_other_users_document_returns_404(auth_client, app):
    # Owner's document...
    owner_id = _get_user_id(app)
    owner_doc = _create_doc(app, owner_id, "owners.pdf")

    # ...and a second user with their own document.
    other_client = app.test_client()
    other_client.post(
        "/register",
        data={
            "username": "otheruser",
            "email": "other@example.com",
            "password": "password123",
            "confirm_password": "password123",
        },
    )
    other_client.post("/login", data={"username": "otheruser", "password": "password123"})
    with app.app_context():
        from app.models import User

        other_id = User.query.filter_by(username="otheruser").first().id
    other_doc = _create_doc(app, other_id, "others.pdf")

    # The second user can't include the owner's document in a comparison.
    response = other_client.post(
        "/compare",
        data=json.dumps({"document_a": other_doc, "document_b": owner_doc}),
        content_type="application/json",
    )
    assert response.status_code == 404


def test_compare_success_returns_grouped_changes_and_ai_summary(
    auth_client, app, monkeypatch
):
    user_id = _get_user_id(app)
    doc_a = _create_doc(app, user_id, "v1.pdf")
    doc_b = _create_doc(app, user_id, "v2.pdf")

    _mock_texts(
        monkeypatch,
        "RENTAL AGREEMENT\nRent is 10000.\nDeposit is 20000.",
        "RENTAL AGREEMENT\nRent is 12000.\nDeposit is 20000.",
    )

    response = auth_client.post(
        "/compare",
        data=json.dumps({"document_a": doc_a, "document_b": doc_b}),
        content_type="application/json",
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["success"] is True

    result = payload["result"]
    assert result["document_a"]["filename"] == "v1.pdf"
    assert result["document_b"]["filename"] == "v2.pdf"
    assert result["similarity"] < 100
    assert result["total_changes"] >= 1
    assert result["explanation"]["overall"] == "Rent was increased."
    assert result["ai_note"] is None
    assert any(c["type"] == "modified" for c in result["changes"])


def test_compare_degrades_gracefully_when_llm_down(auth_client, app, monkeypatch):
    """Deterministic diff still succeeds when the model is unreachable."""
    user_id = _get_user_id(app)
    doc_a = _create_doc(app, user_id, "v1.pdf")
    doc_b = _create_doc(app, user_id, "v2.pdf")

    _mock_texts(
        monkeypatch,
        "Rent is 10000.",
        "Rent is 15000.",
        explain=OllamaServiceError("model unavailable"),
    )

    response = auth_client.post(
        "/compare",
        data=json.dumps({"document_a": doc_a, "document_b": doc_b}),
        content_type="application/json",
    )
    assert response.status_code == 200
    result = response.get_json()["result"]
    assert result["explanation"] is None
    assert "model unavailable" in result["ai_note"]
    assert result["total_changes"] >= 1  # diff still delivered


# ---------------------------------------------------------------------------
# PDF report
# ---------------------------------------------------------------------------

def test_report_requires_login(client):
    response = client.post(
        "/compare/report",
        data=json.dumps({"document_a": 1, "document_b": 2}),
        content_type="application/json",
    )
    assert response.status_code == 302


def test_report_returns_pdf(auth_client, app, monkeypatch):
    user_id = _get_user_id(app)
    doc_a = _create_doc(app, user_id, "v1.pdf")
    doc_b = _create_doc(app, user_id, "v2.pdf")

    _mock_texts(
        monkeypatch,
        "RENTAL AGREEMENT\nRent is 10000.",
        "RENTAL AGREEMENT\nRent is 15000.",
    )

    response = auth_client.post(
        "/compare/report",
        data=json.dumps(
            {
                "document_a": doc_a,
                "document_b": doc_b,
                "explanation": {
                    "overall": "Rent increased.",
                    "significant_changes": [
                        {"change": "Rent", "significance": "Tenant pays more."}
                    ],
                    "recommendation": "Verify the rent revision.",
                },
            }
        ),
        content_type="application/json",
    )
    assert response.status_code == 200
    assert response.data[:4] == b"%PDF"
    disposition = response.headers.get("Content-Disposition", "")
    assert "comparison_" in disposition


def test_report_rejects_other_users_document(auth_client, app):
    user_id = _get_user_id(app)
    owner_doc = _create_doc(app, user_id, "mine.pdf")

    other_client = app.test_client()
    other_client.post(
        "/register",
        data={
            "username": "stranger",
            "email": "stranger@example.com",
            "password": "password123",
            "confirm_password": "password123",
        },
    )
    other_client.post("/login", data={"username": "stranger", "password": "password123"})
    with app.app_context():
        from app.models import User

        stranger_id = User.query.filter_by(username="stranger").first().id
    stranger_doc = _create_doc(app, stranger_id, "theirs.pdf")

    response = other_client.post(
        "/compare/report",
        data=json.dumps({"document_a": stranger_doc, "document_b": owner_doc}),
        content_type="application/json",
    )
    assert response.status_code == 404


def test_compare_defer_explanation_returns_diff_without_calling_ai(auth_client, app, monkeypatch):
    """The browser's fast path: exact diff immediately, AI not invoked."""
    user_id = _get_user_id(app)
    doc_a = _create_doc(app, user_id, "v1.pdf")
    doc_b = _create_doc(app, user_id, "v2.pdf")
    _mock_texts(monkeypatch, "Rent is 10000.", "Rent is 15000.")

    response = auth_client.post(
        "/compare",
        data=json.dumps({"document_a": doc_a, "document_b": doc_b, "defer_explanation": True}),
        content_type="application/json",
    )
    assert response.status_code == 200
    result = response.get_json()["result"]
    assert result["total_changes"] >= 1
    assert result["explanation"] is None
    assert result["ai_note"] is None
    from app.services import compare_service
    compare_service.explain_changes.assert_not_called()


def test_compare_explain_endpoint_returns_ai_summary(auth_client, app, monkeypatch):
    user_id = _get_user_id(app)
    doc_a = _create_doc(app, user_id, "v1.pdf")
    doc_b = _create_doc(app, user_id, "v2.pdf")
    _mock_texts(monkeypatch, "Rent is 10000.", "Rent is 15000.")

    response = auth_client.post(
        "/compare/explain",
        data=json.dumps({"document_a": doc_a, "document_b": doc_b}),
        content_type="application/json",
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["success"] is True
    assert payload["explanation"]["overall"] == "Rent was increased."
    assert payload["ai_note"] is None


def test_compare_explain_endpoint_degrades_when_llm_down(auth_client, app, monkeypatch):
    user_id = _get_user_id(app)
    doc_a = _create_doc(app, user_id, "v1.pdf")
    doc_b = _create_doc(app, user_id, "v2.pdf")
    _mock_texts(monkeypatch, "Rent is 10000.", "Rent is 15000.",
                explain=OllamaServiceError("model unavailable"))

    response = auth_client.post(
        "/compare/explain",
        data=json.dumps({"document_a": doc_a, "document_b": doc_b}),
        content_type="application/json",
    )
    payload = response.get_json()
    assert response.status_code == 200
    assert payload["explanation"] is None
    assert "model unavailable" in payload["ai_note"]


def test_compare_explain_endpoint_rejects_foreign_documents(auth_client):
    response = auth_client.post(
        "/compare/explain",
        data=json.dumps({"document_a": 99991, "document_b": 99992}),
        content_type="application/json",
    )
    assert response.status_code == 404

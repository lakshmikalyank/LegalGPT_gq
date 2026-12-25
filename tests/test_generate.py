"""
tests/test_generate.py

Feature 4 coverage: advanced document generator — guided required-field
validation, AI draft endpoint (LLM mocked), edited-draft export, and
PDF/DOCX format selection with extension-aware downloads.
"""

import json
import os
from unittest.mock import MagicMock

from app.services import pdf_service
from app.services.draft_service import OllamaServiceError

LEGAL_NOTICE_FIELDS = {
    "recipient_name": "John Doe",
    "recipient_address": "123 Main St",
    "subject": "Payment Overdue",
    "body": "Please settle the outstanding amount within 15 days.",
    "sender_name": "Jane Smith",
    "sender_address": "456 Oak Ave",
}

NDA_FIELDS = {
    "party_one": "Acme Pvt Ltd",
    "party_two": "Beta LLP",
    "purpose": "Sharing product designs for evaluation.",
}


# ---------------------------------------------------------------------------
# Guided required-field validation
# ---------------------------------------------------------------------------

def test_generate_rejects_missing_required_fields(auth_client):
    fields = dict(LEGAL_NOTICE_FIELDS)
    del fields["sender_name"]

    response = auth_client.post("/generate/legal_notice", data=fields)
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["success"] is False
    assert "sender_name" in payload["missing"]
    assert "sender name" in payload["message"]


def test_generate_rejects_blank_required_fields(auth_client):
    fields = dict(LEGAL_NOTICE_FIELDS)
    fields["body"] = "   "

    response = auth_client.post("/generate/legal_notice", data=fields)
    assert response.status_code == 400
    assert "body" in response.get_json()["missing"]


def test_missing_required_fields_helper():
    missing = pdf_service.missing_required_fields("legal_notice", {"recipient_name": "x"})
    assert "sender_name" in missing
    assert "recipient_name" not in missing

    # Unknown types have no required list (routes reject them separately).
    assert pdf_service.missing_required_fields("unknown_type", {}) == []


# ---------------------------------------------------------------------------
# DOCX generation
# ---------------------------------------------------------------------------

def test_generate_docx_produces_downloadable_docx(auth_client):
    fields = dict(NDA_FIELDS)
    fields["format"] = "docx"

    response = auth_client.post("/generate/nda", data=fields)
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["success"] is True
    assert payload["document"]["format"] == "docx"

    download = auth_client.get(payload["document"]["download_url"])
    assert download.status_code == 200
    # DOCX files are ZIP containers
    assert download.data[:4] == b"PK\x03\x04"
    disposition = download.headers.get("Content-Disposition", "")
    assert ".docx" in disposition


def test_generate_text_docx_renders_paragraphs(tmp_path):
    filename = pdf_service.generate_text_docx(
        "Rental Agreement",
        "RENTAL AGREEMENT\n\nClause one text.\n\nClause two text.",
        str(tmp_path),
    )
    path = os.path.join(str(tmp_path), filename)
    assert filename.endswith(".docx")
    assert os.path.exists(path)

    from docx import Document

    doc = Document(path)
    all_text = "\n".join(p.text for p in doc.paragraphs)
    assert "RENTAL AGREEMENT" in all_text
    assert "Clause one text." in all_text
    assert "Clause two text." in all_text
    # System disclaimer appended
    assert "not constitute legal advice" in all_text or "does not constitute" in all_text


def test_story_to_blocks_mirrors_pdf_content():
    """The DOCX path derives from the same builders as the PDF path."""
    story = pdf_service._BUILDERS["legal_notice"](
        dict(LEGAL_NOTICE_FIELDS), pdf_service._get_styles()
    )
    blocks = pdf_service._story_to_blocks(story)
    kinds = [k for k, _ in blocks]
    texts = " ".join(t for _, t in blocks)

    assert "title" in kinds
    assert "LEGAL NOTICE" in texts
    assert "John Doe" in texts
    assert "Jane Smith" in texts
    # Disclaimer present as a block (rendered italic-small in DOCX)
    assert "disclaimer" in kinds


# ---------------------------------------------------------------------------
# Edited draft (custom content) export
# ---------------------------------------------------------------------------

def test_generate_with_edited_content_creates_pdf(auth_client):
    content = (
        "CUSTOM DRAFT TITLE\n\n"
        "This paragraph was typed by the user in the editor and must appear "
        "verbatim in the exported document, not the template wording."
    )
    response = auth_client.post(
        "/generate/legal_notice",
        data={**LEGAL_NOTICE_FIELDS, "content": content},
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["success"] is True

    download = auth_client.get(payload["document"]["download_url"])
    assert download.status_code == 200
    assert download.data[:4] == b"%PDF"


def test_generate_with_edited_content_creates_docx(auth_client):
    content = "SHORT FORM AGREEMENT\n\nBody of the edited draft for DOCX export."
    response = auth_client.post(
        "/generate/nda",
        data={**NDA_FIELDS, "content": content, "format": "docx"},
    )
    assert response.status_code == 200
    download = auth_client.get(response.get_json()["document"]["download_url"])
    assert download.data[:4] == b"PK\x03\x04"


def test_generate_rejects_too_short_custom_content(auth_client):
    response = auth_client.post(
        "/generate/legal_notice",
        data={**LEGAL_NOTICE_FIELDS, "content": "tiny"},
    )
    assert response.status_code == 400
    assert "too short" in response.get_json()["message"]


def test_generate_rejects_invalid_format(auth_client):
    response = auth_client.post(
        "/generate/legal_notice",
        data={**LEGAL_NOTICE_FIELDS, "format": "txt"},
    )
    assert response.status_code == 400
    assert "PDF or DOCX" in response.get_json()["message"]


# ---------------------------------------------------------------------------
# AI draft endpoint (LLM mocked)
# ---------------------------------------------------------------------------

def test_draft_requires_login(client):
    response = client.post(
        "/generate/legal_notice/draft",
        data=json.dumps(LEGAL_NOTICE_FIELDS),
        content_type="application/json",
    )
    assert response.status_code == 302


def test_draft_rejects_unknown_type(auth_client):
    response = auth_client.post(
        "/generate/not_a_type/draft",
        data=json.dumps({}),
        content_type="application/json",
    )
    assert response.status_code == 400


def test_draft_validates_required_fields(auth_client):
    response = auth_client.post(
        "/generate/legal_notice/draft",
        data=json.dumps({"recipient_name": "Only one"}),
        content_type="application/json",
    )
    assert response.status_code == 400
    payload = response.get_json()
    assert "sender_name" in payload["missing"]


def test_draft_returns_editable_draft(auth_client, monkeypatch):
    fake_draft = "LEGAL NOTICE\n\n1. Parties\n\nBody drafted for testing."
    mock_draft = MagicMock(return_value=fake_draft)
    monkeypatch.setattr("app.routes.legal.draft_service.draft_document", mock_draft)

    response = auth_client.post(
        "/generate/legal_notice/draft",
        data=json.dumps(LEGAL_NOTICE_FIELDS),
        content_type="application/json",
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["success"] is True
    assert payload["draft"] == fake_draft

    args = mock_draft.call_args
    assert args.args[0] == "legal_notice"
    assert args.args[1]["sender_name"] == "Jane Smith"


def test_draft_llm_error_returns_502(auth_client, monkeypatch):
    monkeypatch.setattr(
        "app.routes.legal.draft_service.draft_document",
        MagicMock(side_effect=OllamaServiceError("model unavailable")),
    )
    response = auth_client.post(
        "/generate/legal_notice/draft",
        data=json.dumps(LEGAL_NOTICE_FIELDS),
        content_type="application/json",
    )
    assert response.status_code == 502
    assert "model unavailable" in response.get_json()["message"]


def test_draft_service_prompt_has_no_disclaimer_instruction():
    """The system appends the disclaimer; the model must not double it."""
    from app.services import draft_service

    assert "Do NOT include any disclaimer" in draft_service.DRAFT_PROMPT_TEMPLATE
    assert "no markdown" in draft_service.DRAFT_PROMPT_TEMPLATE.lower()

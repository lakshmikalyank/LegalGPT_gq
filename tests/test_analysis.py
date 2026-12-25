"""
tests/test_analysis.py

Feature 2 coverage: document analyzer risk review.
Verifies the full-mode analysis shape (risk_flags, suggested_questions,
disclaimer) is preserved through parsing, that summary mode does not
gain full-mode keys, and that translation carries the new fields while
keeping severity tokens machine-readable.
"""

from app.services import rag_service


def test_parse_full_analysis_fills_new_risk_keys():
    """A full-mode response missing the new keys gets them from the fallback."""
    raw = '{"summary": "ok", "important_dates": {}, "people_mentioned": [], ' \
          '"actions_required": [], "important_clauses": []}'

    parsed = rag_service._parse_analysis_json(raw, empty_fallback=rag_service._EMPTY_ANALYSIS)

    assert parsed["risk_flags"] == []
    assert parsed["suggested_questions"] == []
    assert parsed["disclaimer"]
    assert "legal advice" in parsed["disclaimer"].lower()


def test_parse_full_analysis_keeps_model_risk_output():
    """Risk flags produced by the model survive parsing unchanged."""
    raw = (
        '{"summary": "ok", "important_dates": {}, "people_mentioned": [], '
        '"actions_required": [], "important_clauses": [], '
        '"risk_flags": [{"aspect": "Unilateral termination", "severity": "high", '
        '"explanation": "One party may cancel without notice."}], '
        '"suggested_questions": ["Is the notice period negotiable?"], '
        '"disclaimer": "AI-generated information only."}'
    )

    parsed = rag_service._parse_analysis_json(raw, empty_fallback=rag_service._EMPTY_ANALYSIS)

    assert parsed["risk_flags"][0]["severity"] == "high"
    assert parsed["risk_flags"][0]["aspect"] == "Unilateral termination"
    assert parsed["suggested_questions"] == ["Is the notice period negotiable?"]
    assert parsed["disclaimer"] == "AI-generated information only."


def test_parse_summary_mode_does_not_gain_full_mode_keys():
    """Summary mode responses never gain risk keys (shape preservation)."""
    raw = '{"summary": "ok", "important_dates": {}}'

    parsed = rag_service._parse_analysis_json(raw, empty_fallback=rag_service._EMPTY_SUMMARY)

    assert "risk_flags" not in parsed
    assert "suggested_questions" not in parsed
    assert "disclaimer" not in parsed
    assert "people_mentioned" not in parsed


def test_parse_invalid_json_returns_fallback():
    """Malformed LLM output falls back to the full analysis shape."""
    parsed = rag_service._parse_analysis_json("not json at all")

    assert parsed["risk_flags"] == []
    assert parsed["suggested_questions"] == []
    assert parsed["disclaimer"]


def test_translate_analysis_en_preserves_new_keys():
    """Language 'en' passes the new keys through unchanged."""
    analysis = {
        "summary": "s",
        "important_dates": {},
        "people_mentioned": [],
        "actions_required": [],
        "important_clauses": [],
        "risk_flags": [{"aspect": "a", "severity": "medium", "explanation": "e"}],
        "suggested_questions": ["q1"],
        "disclaimer": "d",
        "mode": "full",
        "truncated": False,
    }

    result = rag_service.translate_analysis(analysis, "en")

    assert result["language"] == "en"
    assert result["risk_flags"] == analysis["risk_flags"]
    assert result["suggested_questions"] == ["q1"]
    assert result["disclaimer"] == "d"


def test_translate_analysis_translates_new_fields_keeps_severity(monkeypatch):
    """Non-EN translation covers the new fields but never severity tokens."""
    monkeypatch.setattr(
        rag_service, "translate_list",
        lambda items, language_name: [f"{language_name}:{i}" for i, _ in enumerate(items)],
    )
    monkeypatch.setattr(
        rag_service, "translate_text",
        lambda text, language_name: f"{language_name}:{text}",
    )

    analysis = {
        "summary": "s",
        "important_dates": {},
        "people_mentioned": [],
        "actions_required": [],
        "important_clauses": [],
        "risk_flags": [
            {"aspect": "Liability", "severity": "high", "explanation": "Broad"},
            {"aspect": "Payment", "severity": "weird-value", "explanation": "Late"},
        ],
        "suggested_questions": ["Ask about notice?"],
        "disclaimer": "Not legal advice.",
        "mode": "full",
        "truncated": False,
    }

    result = rag_service.translate_analysis(analysis, "hi")

    assert result["language"] == "hi"
    # severity is never passed through the translator: kept as generated
    assert result["risk_flags"][0]["severity"] == "high"
    assert result["risk_flags"][1]["severity"] == "weird-value"
    # human-readable fields are translated
    assert result["risk_flags"][0]["aspect"] == "Hindi:0"
    assert result["risk_flags"][1]["explanation"] == "Hindi:1"
    assert result["suggested_questions"] == ["Hindi:0"]
    assert result["disclaimer"] == "Hindi:Not legal advice."


def test_translate_analysis_rejects_unknown_language():
    try:
        rag_service.translate_analysis({"summary": "s"}, "xx")
    except ValueError:
        return
    raise AssertionError("expected ValueError for unsupported language")


def test_analysis_prompt_requires_risk_review_fields():
    """The full-mode prompt must keep requesting the new structured keys."""
    template = rag_service.ANALYSIS_PROMPT_TEMPLATE

    for key in ("risk_flags", "suggested_questions", "disclaimer", '"low"', '"medium"', '"high"'):
        assert key in template, f"missing {key} in ANALYSIS_PROMPT_TEMPLATE"

    # Risk output must stay framed as review flags, not legal conclusions.
    assert "NOT as a legal conclusion" in template

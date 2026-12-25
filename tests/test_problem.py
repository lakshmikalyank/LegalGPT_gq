"""
tests/test_problem.py

Feature 3 coverage: Legal Problem Solver (guided categories, validation,
structured plan with system-attached verified links, user-scoped history).
The LLM call itself is mocked — no Ollama dependency in tests.
"""

import json
from unittest.mock import MagicMock

import pytest

from app.models import ProblemSolve, db
from app.services import problem_service


def _get_user_id(app, username="testuser"):
    from app.models import User

    with app.app_context():
        return User.query.filter_by(username=username).first().id


def _register_second_user(client):
    """Register + log in a second user, returning their id via a fresh lookup."""
    client.post(
        "/register",
        data={
            "username": "otheruser",
            "email": "other@example.com",
            "password": "password123",
            "confirm_password": "password123",
        },
    )
    client.post("/login", data={"username": "otheruser", "password": "password123"})


FAKE_PLAN = {
    "needs_more_info": False,
    "missing_information": [],
    "situation_overview": "A deposit dispute between tenant and landlord.",
    "applicable_laws": [
        {"law": "State Rent Act", "relevance": "Governs deposit recovery."}
    ],
    "recommended_steps": [
        {"step": 1, "action": "Send written notice", "detail": "By registered post.", "timeline": "Within 7 days"}
    ],
    "checklist": ["Collect lease copy"],
    "evidence_needed": ["Lease agreement"],
    "escalation": "Consult an advocate if refused.",
    "disclaimer": "Not legal advice.",
    "category": "property",
    "category_label": "Property / Landlord–Tenant Dispute",
    "verified_links": [
        {"title": "Dept of Legal Affairs", "url": "https://www.legalaffairs.gov.in", "description": "x"}
    ],
    "links_verified_on": "2026-10-24",
}


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def test_problem_page_requires_login(client):
    response = client.get("/problem-solver")
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_problem_page_renders_categories(auth_client):
    response = auth_client.get("/problem-solver")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "Legal Problem Solver" in html
    assert "consumer" in html           # category keys present as option values
    assert "cyber" in html
    assert "Get Next Steps" in html


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def test_solve_rejects_unknown_category(auth_client):
    response = auth_client.post(
        "/problem-solver/solve",
        data=json.dumps({"category": "not-a-category", "description": "x" * 80}),
        content_type="application/json",
    )
    assert response.status_code == 400
    assert response.get_json()["success"] is False


def test_solve_rejects_short_description(auth_client):
    response = auth_client.post(
        "/problem-solver/solve",
        data=json.dumps({"category": "consumer", "description": "too short"}),
        content_type="application/json",
    )
    assert response.status_code == 400
    assert str(problem_service.MIN_DESCRIPTION_CHARS) in response.get_json()["message"]


def test_solve_requires_login(client):
    response = client.post(
        "/problem-solver/solve",
        data=json.dumps({"category": "consumer", "description": "x" * 80}),
        content_type="application/json",
    )
    assert response.status_code == 302


# ---------------------------------------------------------------------------
# Successful solve (LLM mocked)
# ---------------------------------------------------------------------------

def test_solve_success_returns_plan_and_saves_history(auth_client, app, monkeypatch):
    mock_solve = MagicMock(return_value=dict(FAKE_PLAN))
    monkeypatch.setattr("app.routes.problem.problem_service.solve", mock_solve)

    description = "My landlord is refusing to return my deposit even after I vacated."
    response = auth_client.post(
        "/problem-solver/solve",
        data=json.dumps(
            {"category": "property", "description": description, "state": "Karnataka"}
        ),
        content_type="application/json",
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["success"] is True
    assert payload["result"]["category_label"] == "Property / Landlord–Tenant Dispute"
    assert payload["result"]["verified_links"][0]["url"].startswith("https://")
    assert payload["result"]["links_verified_on"] == "2026-10-24"
    assert payload["solve_id"]

    # The plan is stored for this user only.
    with app.app_context():
        record = ProblemSolve.query.get(payload["solve_id"])
        assert record is not None
        assert record.category == "property"
        stored = json.loads(record.result_json)
        assert stored["situation_overview"] == FAKE_PLAN["situation_overview"]

    # Mock received the normalized inputs.
    kwargs = mock_solve.call_args.kwargs
    assert kwargs["category_key"] == "property"
    assert kwargs["description"] == description
    assert kwargs["state"] == "Karnataka"


def test_solve_llm_error_returns_502(auth_client, app, monkeypatch):
    monkeypatch.setattr(
        "app.routes.problem.problem_service.solve",
        MagicMock(side_effect=problem_service.OllamaServiceError("model unavailable")),
    )
    response = auth_client.post(
        "/problem-solver/solve",
        data=json.dumps({"category": "consumer", "description": "x" * 80}),
        content_type="application/json",
    )
    assert response.status_code == 502
    assert "model unavailable" in response.get_json()["message"]


# ---------------------------------------------------------------------------
# History (user-scoped)
# ---------------------------------------------------------------------------

def test_history_is_scoped_to_owner(auth_client, app):
    user_id = _get_user_id(app)
    with app.app_context():
        record = ProblemSolve(
            user_id=user_id,
            category="consumer",
            description="x" * 60,
            result_json=json.dumps(FAKE_PLAN),
        )
        db.session.add(record)
        db.session.commit()
        record_id = record.id

    # Owner can read it.
    own = auth_client.get(f"/problem-solver/history/{record_id}")
    assert own.status_code == 200
    assert own.get_json()["result"]["situation_overview"]

    # Another user (separate client session) gets 404 — no existence leak,
    # no data exposure.
    other_client = app.test_client()
    _register_second_user(other_client)
    other = other_client.get(f"/problem-solver/history/{record_id}")
    assert other.status_code == 404


def test_history_missing_returns_404(auth_client):
    response = auth_client.get("/problem-solver/history/999999")
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# Service-level guarantees
# ---------------------------------------------------------------------------

def test_categories_reference_only_verified_gov_links():
    """Every category link must resolve to OFFICIAL_LINKS and use an
    official Indian government domain over https — this is the guard that
    keeps unverified/invented URLs out of the UI."""
    from urllib.parse import urlparse

    assert problem_service.LINKS_VERIFIED_ON

    for key, cat in problem_service.CATEGORIES.items():
        assert cat["links"], f"category {key} has no links"
        for link_name in cat["links"]:
            link = problem_service.OFFICIAL_LINKS[link_name]
            parsed = urlparse(link["url"])
            assert parsed.scheme == "https", link["url"]
            assert parsed.hostname and (
                parsed.hostname.endswith(".gov.in")
                or parsed.hostname.endswith(".nic.in")
                or parsed.hostname.endswith(".org.in")
                or parsed.hostname == "gov.in"
            ), f"non-official domain: {link['url']}"
            assert link["title"] and link["description"]


def test_get_category_unknown_raises():
    with pytest.raises(ValueError):
        problem_service.get_category("does-not-exist")


def test_parse_json_response_handles_fences_and_commentary():
    fenced = '```json\n{"needs_more_info": true, "checklist": ["a"]}\n```'
    assert problem_service._parse_json_response(fenced)["needs_more_info"] is True

    chatty = 'Here is the plan:\n{"needs_more_info": false, "checklist": []}\nHope that helps!'
    assert problem_service._parse_json_response(chatty)["needs_more_info"] is False

    with pytest.raises(ValueError):
        problem_service._parse_json_response("no json here at all")


def test_normalize_coerces_and_caps_llm_output():
    messy = {
        "needs_more_info": "yes",  # truthy string -> True
        "missing_information": ["keep", 42, {"text": "wrapped"}, "", "second"],
        "situation_overview": 12345,  # not a string -> fallback
        "applicable_laws": [{"law": "  Contract Act 1872 ", "relevance": "x"}, {"relevance": "no law"}],
        "recommended_steps": [
            {"action": "First", "detail": "d", "timeline": "now"},
            {"action": "Second"},
            "not-a-dict",
        ],
        "checklist": {"not": "a list"},
        "evidence_needed": ["ok"] * 50,
        "escalation": None,
        "disclaimer": "",
    }

    plan = problem_service._normalize(messy)

    assert plan["needs_more_info"] is True
    # non-string items dropped, wrapped dict unwrapped, empty dropped
    assert plan["missing_information"][0] == "keep"
    assert "wrapped" in plan["missing_information"]
    # fallback text for non-string overview
    assert plan["situation_overview"] == problem_service._EMPTY_PROBLEM_PLAN["situation_overview"]
    # entry without a law name dropped, trimmed names kept
    assert len(plan["applicable_laws"]) == 1
    assert plan["applicable_laws"][0]["law"] == "Contract Act 1872"
    # steps renumbered sequentially, non-dict dropped
    assert [s["step"] for s in plan["recommended_steps"]] == [1, 2]
    # non-list checklist becomes empty
    assert plan["checklist"] == []
    # evidence capped
    assert len(plan["evidence_needed"]) <= 12
    # fallbacks for empty escalation/disclaimer
    assert plan["escalation"] == problem_service._EMPTY_PROBLEM_PLAN["escalation"]
    assert plan["disclaimer"] == problem_service._EMPTY_PROBLEM_PLAN["disclaimer"]


def test_prompt_never_asks_model_for_links():
    """The system attaches links; the model must never output URLs."""
    template = problem_service.PROBLEM_PROMPT_TEMPLATE
    assert "Never output URLs" in template
    assert "needs_more_info" in template
    assert "verified" in template.lower() or "verified links are" in template


def test_parse_recovers_plan_from_truncated_model_output():
    """A reply cut off by the token limit keeps every completed field
    instead of degrading to the generic fallback plan."""
    full = {
        "needs_more_info": False,
        "missing_information": [],
        "situation_overview": "A laptop arrived with a cracked screen.",
        "applicable_laws": [{"law": "Consumer Protection Act 2019", "relevance": "Defective goods"}],
        "recommended_steps": [
            {"step": 1, "action": "Send written complaint", "detail": "Email the seller.", "timeline": "Immediately"},
            {"step": 2, "action": "Call 1915", "detail": "National Consumer Helpline.", "timeline": "Within 7 days"},
        ],
        "checklist": ["Keep the invoice"],
    }
    raw = json.dumps(full)
    cut = raw[: raw.index('"checklist"') + 25]  # cut off inside the checklist

    parsed = problem_service._parse_json_response(cut)

    assert parsed["situation_overview"] == full["situation_overview"]
    assert len(parsed["recommended_steps"]) == 2
    assert problem_service._parse_json_response(raw) == full


def test_parse_still_rejects_text_without_json():
    with pytest.raises(ValueError):
        problem_service._parse_json_response("no json here at all")

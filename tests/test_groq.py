"""
tests/test_groq.py

Coverage for the Problem-Solver-only Groq cloud provider:
provider selection, configuration errors, model selection, mocked
streaming/blocking generation, API failure classes, persistence, provider
isolation (everything else stays on Ollama), and access control.

All Groq responses are mocked — no network and no API key is ever
printed. The real-API smoke test (scripts/smoke_groq_problem_solver.py)
is run separately and only when a key is configured.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.models import ProblemSolve, db
from app.services import groq_service, problem_service
from app.services.rag_service import OllamaServiceError


@pytest.fixture(autouse=True)
def _reset_groq_state():
    """Drop cached client/model between tests so monkeypatched Config
    class attributes take effect."""
    groq_service.reset_cached_state()
    yield
    groq_service.reset_cached_state()


def _enable_groq(monkeypatch, api_key="k-test-never-print"):
    """Switch the Problem Solver to Groq for this test (does not touch
    other providers)."""
    monkeypatch.setattr("config.Config.PROBLEM_SOLVER_PROVIDER", "groq")
    monkeypatch.setattr("config.Config.GROQ_API_KEY", api_key)


class _Chunk:
    """Mimics a Groq streaming chat chunk: chunk.choices[0].delta.content."""

    def __init__(self, content=None):
        delta = SimpleNamespace(content=content) if content is not None else None
        self.choices = [SimpleNamespace(delta=delta)] if delta else []


def _blocking_response(text):
    """Mimics a non-streaming Groq chat completion: response.choices[0].message.content."""
    return SimpleNamespace(choices=[
        SimpleNamespace(message=SimpleNamespace(content=text))
    ])


def _groq_client_fixture(monkeypatch, chunks=(), create_side_effect=None):
    """Replace groq_service._get_client with a fake SDK client."""
    fake = MagicMock()
    if create_side_effect is not None:
        fake.chat.completions.create.side_effect = create_side_effect
    else:
        fake.chat.completions.create.return_value = iter(list(chunks))
    monkeypatch.setattr(groq_service, "_get_client", lambda: fake)
    return fake


def _groq_blocking_fixture(monkeypatch, text):
    """Fake client whose create() returns a non-streaming response."""
    fake = MagicMock()
    fake.chat.completions.create.return_value = _blocking_response(text)
    monkeypatch.setattr(groq_service, "_get_client", lambda: fake)
    return fake


VALID_PLAN_JSON = json.dumps({
    "needs_more_info": False,
    "missing_information": [],
    "situation_overview": "A defective product complaint.",
    "applicable_laws": [{"law": "Consumer Protection Act 2019", "relevance": "covers defects"}],
    "recommended_steps": [{"step": 1, "action": "Send written complaint",
                           "detail": "Include invoice copy.", "timeline": "Immediately"}],
    "checklist": ["Collect invoice"],
    "evidence_needed": ["Invoice", "Warranty card"],
    "escalation": "District Consumer Commission if unresolved.",
    "disclaimer": "Not legal advice.",
})


# ---------------------------------------------------------------------------
# Provider selection / isolation
# ---------------------------------------------------------------------------

def test_provider_not_groq_means_ollama(monkeypatch):
    """Contract: only the exact value 'groq' enables the cloud provider;
    anything else (including the explicit 'ollama' default and unset)
    keeps the local Ollama/Qwen path."""
    monkeypatch.setattr("config.Config.PROBLEM_SOLVER_PROVIDER", "ollama")
    assert problem_service.groq_service.is_enabled() is False

    monkeypatch.setattr("config.Config.PROBLEM_SOLVER_PROVIDER", "")
    assert problem_service.groq_service.is_enabled() is False

    monkeypatch.setattr("config.Config.PROBLEM_SOLVER_PROVIDER", "GROQ")
    # values are normalised to lowercase at config load; a stray upper-case
    # value must still NOT be treated as enabled
    assert problem_service.groq_service.is_enabled() is False


def test_stream_with_ollama_provider_uses_local_builder_not_groq(
    auth_client, monkeypatch
):
    """Regression: with the local provider selected, streaming goes through
    the local Ollama builder and never touches the Groq client."""
    monkeypatch.setattr("config.Config.PROBLEM_SOLVER_PROVIDER", "ollama")
    _groq_client_fixture(
        monkeypatch, create_side_effect=AssertionError("Groq must not be called")
    )
    llm_mock = MagicMock()
    llm_mock.stream.return_value = iter(['{"needs_more_info": false}'])
    monkeypatch.setattr("app.services.problem_service._build_llm", lambda *a, **k: llm_mock)

    response = auth_client.post(
        "/problem-solver/solve/stream",
        data=json.dumps({"category": "consumer", "description": "x" * 80}),
        content_type="application/json",
    )
    # Reading the body is what drives the streamed generator (lazy source).
    body = response.get_data(as_text=True)
    assert response.status_code == 200
    assert '"done"' in body
    llm_mock.stream.assert_called_once()


# ---------------------------------------------------------------------------
# Configuration errors
# ---------------------------------------------------------------------------

def test_stream_with_groq_enabled_but_no_api_key(auth_client, app, monkeypatch):
    """Groq enabled but key missing -> useful error, NO record, and the
    Ollama path is NOT silently used as a fallback."""
    _enable_groq(monkeypatch, api_key=None)
    monkeypatch.setattr(
        "app.services.problem_service._build_llm",
        MagicMock(side_effect=AssertionError("Ollama must not be used as fallback")),
    )

    response = auth_client.post(
        "/problem-solver/solve/stream",
        data=json.dumps({"category": "consumer", "description": "x" * 80}),
        content_type="application/json",
    )
    event = _last_event(response)
    assert event["event"] == "error"
    assert "GROQ_API_KEY" in event["message"]
    assert '"done"' not in response.get_data(as_text=True)

    with app.app_context():
        assert ProblemSolve.query.count() == 0


def test_groq_error_is_a_subclass_of_ollama_error_for_route_handling():
    """The blocking route catches OllamaServiceError -> 502 with a friendly
    message; GroqServiceError must ride the same channel."""
    assert issubclass(groq_service.GroqServiceError, OllamaServiceError)


# ---------------------------------------------------------------------------
# Streaming with mocked Groq
# ---------------------------------------------------------------------------

def test_stream_with_groq_success_persists_history(auth_client, app, monkeypatch):
    _enable_groq(monkeypatch)
    monkeypatch.setattr("config.Config.GROQ_MODEL", "test-groq-model")
    fake = _groq_client_fixture(
        monkeypatch, chunks=[_Chunk('```json\n{"needs_more_info": fal'),
                             _Chunk('se, "checklist": ["a"]}'),
                             _Chunk(None)]
    )

    response = auth_client.post(
        "/problem-solver/solve/stream",
        data=json.dumps({"category": "consumer", "description": "x" * 80}),
        content_type="application/json",
    )
    assert response.status_code == 200

    events = [json.loads(l) for l in response.get_data(as_text=True).splitlines() if l.strip()]
    kinds = [e["event"] for e in events]
    assert kinds[0] == "start"
    assert kinds[-1] == "done"
    done = events[-1]
    assert done["result"]["needs_more_info"] is False
    assert done["solve_id"] is not None

    # Configured GROQ_MODEL reaches the API call.
    assert fake.chat.completions.create.call_args.kwargs["model"] == "test-groq-model"
    assert fake.chat.completions.create.call_args.kwargs["stream"] is True

    # Persisted exactly once for this user (no duplicates).
    with app.app_context():
        assert ProblemSolve.query.count() == 1
        record = db.session.get(ProblemSolve, done["solve_id"])
        assert record.category == "consumer"


def test_stream_empty_groq_output_is_error_not_success(auth_client, app, monkeypatch):
    _enable_groq(monkeypatch)
    monkeypatch.setattr("config.Config.GROQ_MODEL", "test-groq-model")
    _groq_client_fixture(monkeypatch, chunks=[_Chunk(None)])

    response = auth_client.post(
        "/problem-solver/solve/stream",
        data=json.dumps({"category": "consumer", "description": "x" * 80}),
        content_type="application/json",
    )
    assert _last_event(response)["event"] == "error"

    with app.app_context():
        assert ProblemSolve.query.count() == 0


def test_stream_groq_malformed_output_still_serves_links_and_disclaimer(
    auth_client, app, monkeypatch
):
    """Pre-existing tolerance: unparseable model output degrades to the
    fallback plan (with verified links) instead of failing the request."""
    _enable_groq(monkeypatch)
    monkeypatch.setattr("config.Config.GROQ_MODEL", "test-groq-model")
    _groq_client_fixture(monkeypatch, chunks=[_Chunk("no json here at all")])

    response = auth_client.post(
        "/problem-solver/solve/stream",
        data=json.dumps({"category": "consumer", "description": "x" * 80}),
        content_type="application/json",
    )
    assert '"done"' in response.get_data(as_text=True)
    with app.app_context():
        record = ProblemSolve.query.one()
        plan = json.loads(record.result_json)
        assert plan["verified_links"]
        assert plan["disclaimer"]


# ---------------------------------------------------------------------------
# API failure classes
# ---------------------------------------------------------------------------

def _post_stream_error(auth_client, monkeypatch, create_side_effect):
    """Configure a Groq client whose create() fails, then post one
    streaming solve and return the response."""
    _enable_groq(monkeypatch)
    monkeypatch.setattr("config.Config.GROQ_MODEL", "test-groq-model")
    _groq_client_fixture(monkeypatch, create_side_effect=create_side_effect)
    return auth_client.post(
        "/problem-solver/solve/stream",
        data=json.dumps({"category": "consumer", "description": "x" * 80}),
        content_type="application/json",
    )


def _last_event(response):
    events = [json.loads(l) for l in response.get_data(as_text=True).splitlines() if l.strip()]
    return events[-1]


def test_stream_groq_rate_limit(auth_client, monkeypatch):
    from groq import RateLimitError

    exc = RateLimitError("429 Too Many Requests",
                         response=MagicMock(status_code=429), body=None)
    response = _post_stream_error(auth_client, monkeypatch, exc)
    event = _last_event(response)
    assert event["event"] == "error"
    assert "rate limit" in event["message"].lower()
    assert "GROQ_API_KEY" not in event["message"]  # never leak config
    assert "k-test-never-print" not in response.get_data(as_text=True)


def test_stream_groq_auth_failure(auth_client, monkeypatch):
    from groq import AuthenticationError

    exc = AuthenticationError("401", response=MagicMock(status_code=401), body=None)
    response = _post_stream_error(auth_client, monkeypatch, exc)
    event = _last_event(response)
    assert event["event"] == "error"
    assert "api key" in event["message"].lower()
    assert "k-test-never-print" not in response.get_data(as_text=True)


def test_stream_groq_model_not_found(auth_client, monkeypatch):
    from groq import NotFoundError

    exc = NotFoundError("404 model",
                        response=MagicMock(status_code=404), body=None)
    response = _post_stream_error(auth_client, monkeypatch, exc)
    event = _last_event(response)
    assert event["event"] == "error"
    assert "GROQ_MODEL" in event["message"]


def test_stream_groq_generic_network_error(auth_client, monkeypatch):
    response = _post_stream_error(
        auth_client, monkeypatch,
        ConnectionError("connection refused"),
    )
    event = _last_event(response)
    assert event["event"] == "error"
    assert event["message"]  # a useful, non-empty message
    assert "Traceback" not in event["message"]


# ---------------------------------------------------------------------------
# Model auto-discovery (no invented model id)
# ---------------------------------------------------------------------------

def test_model_auto_selected_from_account_listing(auth_client, app, monkeypatch):
    _enable_groq(monkeypatch)
    monkeypatch.setattr("config.Config.GROQ_MODEL", "")

    fake = MagicMock()
    fake.models.list.return_value = SimpleNamespace(data=[
        SimpleNamespace(id="gemma2-9b-it", active=True),
        SimpleNamespace(id="llama-3.3-70b-versatile", active=True),
        SimpleNamespace(id="whisper-large-v3", active=True),
    ])
    fake.chat.completions.create.return_value = iter(
        [_Chunk(json.dumps({"needs_more_info": False}))]
    )
    monkeypatch.setattr(groq_service, "_get_client", lambda: fake)

    response = auth_client.post(
        "/problem-solver/solve/stream",
        data=json.dumps({"category": "consumer", "description": "x" * 80}),
        content_type="application/json",
    )
    assert '"done"' in response.get_data(as_text=True)
    model_used = fake.chat.completions.create.call_args.kwargs["model"]
    # prefers the general-purpose llama-3.x family over the first item
    assert model_used == "llama-3.3-70b-versatile"


def test_model_discovery_listing_failure_is_friendly(auth_client, monkeypatch):
    _enable_groq(monkeypatch)
    monkeypatch.setattr("config.Config.GROQ_MODEL", "")

    fake = MagicMock()
    fake.models.list.side_effect = ConnectionError("dns failure")
    monkeypatch.setattr(groq_service, "_get_client", lambda: fake)

    response = auth_client.post(
        "/problem-solver/solve/stream",
        data=json.dumps({"category": "consumer", "description": "x" * 80}),
        content_type="application/json",
    )
    event = _last_event(response)
    assert event["event"] == "error"
    assert event["message"]


# ---------------------------------------------------------------------------
# Blocking solve() through Groq
# ---------------------------------------------------------------------------

def test_blocking_solve_with_groq_success_and_category(
    auth_client, monkeypatch
):
    _enable_groq(monkeypatch)
    monkeypatch.setattr("config.Config.GROQ_MODEL", "test-groq-model")
    fake = _groq_blocking_fixture(monkeypatch, VALID_PLAN_JSON)
    # Ollama must not be touched on the Groq path
    monkeypatch.setattr(
        "app.services.problem_service._build_llm",
        MagicMock(side_effect=AssertionError("Ollama must not be used")),
    )

    plan = problem_service.solve(
        category_key="family",
        description="We are seeking custody and maintenance arrangements "
                    "after separation.",
        state="Karnataka",
    )
    assert plan["category"] == "family"
    assert plan["category_label"] == "Family / Marriage / Matrimonial"
    assert plan["recommended_steps"][0]["step"] == 1
    assert fake.chat.completions.create.call_args.kwargs["model"] == "test-groq-model"


def test_blocking_solve_groq_empty_response_raises(auth_client, monkeypatch):
    _enable_groq(monkeypatch)
    monkeypatch.setattr("config.Config.GROQ_MODEL", "test-groq-model")
    _groq_blocking_fixture(monkeypatch, "")

    with pytest.raises(problem_service.OllamaServiceError):
        problem_service.solve(category_key="consumer", description="x" * 80)


# ---------------------------------------------------------------------------
# CSRF / access control (unchanged workflow contract)
# ---------------------------------------------------------------------------

def test_groq_stream_requires_login(app, monkeypatch):
    _enable_groq(monkeypatch)
    client = app.test_client()
    response = client.post(
        "/problem-solver/solve/stream",
        data=json.dumps({"category": "consumer", "description": "x" * 80}),
        content_type="application/json",
    )
    assert response.status_code == 302


def test_problem_page_shows_cloud_privacy_notice_when_groq_enabled(
    auth_client, monkeypatch
):
    _enable_groq(monkeypatch)
    html = auth_client.get("/problem-solver").get_data(as_text=True)
    assert "Cloud processing" in html
    assert "Groq" in html

    monkeypatch.setattr("config.Config.PROBLEM_SOLVER_PROVIDER", "ollama")
    html_local = auth_client.get("/problem-solver").get_data(as_text=True)
    assert "Cloud processing" not in html_local


def test_groq_never_logs_or_echoes_the_api_key(auth_client, monkeypatch, caplog):
    """Security guarantee: a failing Groq call must not echo the API key
    into error messages, responses, or log records."""
    fake_key = "gsk_absolute_fake_for_security_test"
    _enable_groq(monkeypatch, api_key=fake_key)
    monkeypatch.setattr("config.Config.GROQ_MODEL", "test-groq-model")
    _groq_client_fixture(
        monkeypatch, create_side_effect=ConnectionError("boom")
    )

    with caplog.at_level("WARNING"):
        response = auth_client.post(
            "/problem-solver/solve/stream",
            data=json.dumps({"category": "consumer", "description": "x" * 80}),
            content_type="application/json",
        )

    all_text = response.get_data(as_text=True)
    assert fake_key not in all_text
    for record in caplog.records:
        assert fake_key not in record.getMessage()


def test_groq_payload_sends_only_the_prompt(monkeypatch):
    """Privacy: exactly one user message (the self-contained Problem
    Solver prompt) is transmitted — no documents, history, or metadata."""
    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return iter([_Chunk("{}")])

    _enable_groq(monkeypatch)
    monkeypatch.setattr("config.Config.GROQ_MODEL", "test-groq-model")
    _groq_client_fixture(monkeypatch, create_side_effect=fake_create)

    list(problem_service.stream_solve(
        category_key="consumer", description="x" * 80
    ))

    assert len(captured["messages"]) == 1
    message = captured["messages"][0]
    assert message["role"] == "user"
    assert message["content"].endswith("x" * 80) or ("x" * 80) in message["content"]
    # Only the prompt-derived fields are transmitted.
    assert set(captured.keys()) == {"messages", "temperature", "max_tokens", "model", "stream"}


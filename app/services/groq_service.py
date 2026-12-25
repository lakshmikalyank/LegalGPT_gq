"""
app.services.groq_service

Optional cloud provider for the Legal Problem Solver and AI Chat.

The Problem Solver and AI Chat can use Groq's chat-completions API
instead of the local Ollama/Qwen model. This module is the ONLY place the
Groq SDK is touched; document analysis, drafting and translation keep
using the local Ollama integration in rag_service.py regardless of these
settings.

Privacy notes (deliberately enforced here):
  * The Problem Solver transmits only its self-contained prompt (category
    hint + user's description and optional fields).
  * AI Chat transmits the grounded prompt (the retrieved document chunks
    and the user's question) only when CHAT_PROVIDER=groq; embeddings and
    database records are never sent.
  * The API key is never logged, and user content is not written to the
    log either.
"""

import logging

from config import Config
from app.services.rag_service import OllamaServiceError

logger = logging.getLogger(__name__)


class GroqServiceError(OllamaServiceError):
    """
    Raised when a Groq call fails, carrying a user-displayable message.

    Subclasses OllamaServiceError so the Problem Solver routes — which
    already translate OllamaServiceError into a friendly 502 JSON body —
    surface cloud-provider failures through the exact same channel
    without any changes to their error-handling behaviour.
    """
    pass


# ==========================================================================
# Configuration helpers
# ==========================================================================

def is_enabled():
    """
    The Problem Solver uses Groq only when it is explicitly configured.

    Any value other than "groq" keeps the previous local Ollama/Qwen
    behaviour, so deployments without Groq are unaffected.
    """
    return is_global() or Config.PROBLEM_SOLVER_PROVIDER == "groq"


def is_chat_enabled():
    """
    AI Chat uses Groq only when CHAT_PROVIDER is explicitly set to "groq".

    Any other value (including the default "ollama") keeps the existing
    local Ollama/Qwen RAG chat behaviour.
    """
    return is_global() or getattr(Config, "CHAT_PROVIDER", "ollama") == "groq"


def is_global():
    """True when AI_PROVIDER=groq: every AI feature uses Groq."""
    return getattr(Config, "AI_PROVIDER", "ollama") == "groq"


_client = None             # cached Groq SDK client
_discovered_model = None   # cached auto-selected model id


def _missing_key_message(provider_label, provider_env):
    return (
        f"Groq is selected for {provider_label} "
        f"({provider_env}=groq) but GROQ_API_KEY is not set. "
        "Add your Groq API key to the .env file, or set "
        f"{provider_env}=ollama to use the local model."
    )


def _require_problem_solver_enabled():
    if not is_enabled():
        raise GroqServiceError(
            "The Groq provider is not enabled for the Problem Solver "
            "(PROBLEM_SOLVER_PROVIDER is not 'groq')."
        )


def _require_chat_enabled():
    if not is_chat_enabled():
        raise GroqServiceError(
            "The Groq provider is not enabled for AI Chat "
            "(CHAT_PROVIDER is not 'groq')."
        )


def _require_config():
    """
    Validate the Groq configuration the same way every call needs.

    Returns:
        str: The API key.

    Raises:
        GroqServiceError: With a user-displayable message when Groq is
            enabled but the key is missing. Never silently falls back to
            Ollama: a misconfiguration must be visible to the user.
    """
    _require_problem_solver_enabled()

    api_key = (Config.GROQ_API_KEY or "").strip()
    if not api_key:
        raise GroqServiceError(
            _missing_key_message("the Problem Solver", "PROBLEM_SOLVER_PROVIDER")
        )
    return api_key


def _get_client():
    """Return the cached Groq SDK client (built lazily)."""
    global _client
    api_key = (Config.GROQ_API_KEY or "").strip()
    if not api_key:
        # Provider callers validate their feature flag before this; the
        # missing-key message still names the enabled provider so a
        # misconfiguration is visible to the user (never a silent switch).
        if is_global():
            raise GroqServiceError(
                "The AI service is not configured: GROQ_API_KEY is not set "
                "on the server."
            )
        if is_enabled():
            raise GroqServiceError(
                _missing_key_message("the Problem Solver", "PROBLEM_SOLVER_PROVIDER")
            )
        if is_chat_enabled():
            raise GroqServiceError(_missing_key_message("AI Chat", "CHAT_PROVIDER"))
        raise GroqServiceError(
            "Groq is not configured: GROQ_API_KEY is not set. "
            "Add your Groq API key to the .env file."
        )
    if _client is None:
        from groq import Groq

        _client = Groq(
            api_key=api_key,
            timeout=Config.GROQ_TIMEOUT_SECONDS,
            max_retries=0,  # user-initiated requests are retried manually
        )
    return _client


def resolve_model(client, provider_env="PROBLEM_SOLVER_PROVIDER"):
    """
    Return the Groq model id used for Problem Solver / AI Chat generations.

    Uses the configured GROQ_MODEL when set. Otherwise lists the models
    available to the account and auto-selects one, preferring the
    general-purpose llama-3.x family. The selection is cached, and only
    the model id (never the key) is logged.

    Raises:
        GroqServiceError: On API failure or when no model is available.
    """
    if (Config.GROQ_MODEL or "").strip():
        return Config.GROQ_MODEL

    global _discovered_model
    if _discovered_model:
        return _discovered_model

    try:
        listing = client.models.list()
        ids = [
            m.id
            for m in listing.data
            if getattr(m, "active", True) and getattr(m, "id", None)
        ]
    except Exception as exc:
        raise GroqServiceError(_friendly_error(exc, provider_env)) from exc

    if not ids:
        raise GroqServiceError(
            "No models are available to the configured Groq account key. "
            "Set GROQ_MODEL explicitly, or check the key in the Groq console."
        )

    # Prefer gpt-oss-120b (Groq moved Llama 3.x off free/developer
    # accounts in August 2026); never fall back to a speech or guard model.
    chat_ids = [
        mid for mid in ids
        if not any(k in mid for k in ("whisper", "guard", "orpheus", "tts"))
    ] or ids
    preferred = ("openai/gpt-oss-120b", "llama-3.3", "openai/gpt-oss", "llama-3")
    _discovered_model = next(
        (mid for p in preferred for mid in chat_ids if mid.startswith(p)),
        chat_ids[0],
    )
    # Model id only — never log the key or user content.
    logger.info("Groq model auto-selected: %s", _discovered_model)
    return _discovered_model


# ==========================================================================
# Error handling
# ==========================================================================

def _friendly_error(exc, provider_env="PROBLEM_SOLVER_PROVIDER"):
    """_describe_error(), minus the "use Ollama" hint when AI_PROVIDER=groq."""
    message = _describe_error(exc, provider_env)
    if is_global():
        message = message.replace(
            f", or set {provider_env}=ollama to use the local model", ""
        )
    return message


def _describe_error(exc, provider_env):
    """
    Translate a Groq SDK exception into a user-displayable message.
    Never includes the API key or the submitted prompt text.
    """
    name = type(exc).__name__.lower()
    code = getattr(exc, "status_code", None)

    if code == 413:
        return (
            "This request is too large for the Groq account's per-minute "
            "token limit. Try a shorter document, or ask the administrator "
            "to raise the Groq plan limits."
        )

    if code in (401, 403) or "authentication" in name or "permission" in name:
        return (
            "Groq rejected the API key (authentication failed). Check "
            "GROQ_API_KEY in the server's .env file."
        )
    if code == 429 or "rate" in name:
        return (
            "Groq's rate limit was reached (the API key's request quota). "
            "Please wait a moment and try again, or set "
            f"{provider_env}=ollama to use the local model."
        )
    if code == 404 or "notfound" in name:
        return (
            f"The Groq model could not be used for this account "
            f"(model: {Config.GROQ_MODEL or 'auto-selected'}). Set "
            "GROQ_MODEL to a model available to this Groq account."
        )
    if code == 400:
        return (
            "Groq rejected the request. This is usually caused by a model "
            "name that your account cannot use — check GROQ_MODEL."
        )
    if "timeout" in name:
        return (
            "The Groq request timed out. Please try again, or set "
            f"{provider_env}=ollama to use the local model."
        )
    if "connection" in name or "connect" in name:
        return (
            "Could not reach the Groq API (network error). Please check the "
            "server's internet connection and try again, or set "
            f"{provider_env}=ollama to use the local model."
        )
    return (
        "The Groq cloud AI is unavailable right now "
        f"({type(exc).__name__}). Please try again, or set "
        f"{provider_env}=ollama to use the local model."
    )


# ==========================================================================
# Generation (streaming + blocking)
# ==========================================================================

def _payload(prompt, max_tokens=None):
    """
    Build the chat-completions kwargs. The whole prompt is sent as a
    single user message: both the Problem Solver template and the RAG
    chat prompt are self-contained.
    """
    return {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": max_tokens or Config.GROQ_NUM_PREDICT,
    }


def _add_reasoning_effort(kwargs, effort=None):
    """gpt-oss models accept reasoning_effort; other models reject it."""
    effort = effort or getattr(Config, "GROQ_REASONING_EFFORT", "")
    if effort and kwargs["model"].startswith("openai/gpt-oss"):
        kwargs["reasoning_effort"] = effort


def _stream_with_client(client, prompt, provider_env):
    kwargs = _payload(prompt)
    kwargs["model"] = resolve_model(client, provider_env)
    _add_reasoning_effort(kwargs)
    kwargs["stream"] = True

    try:
        stream = client.chat.completions.create(**kwargs)
        for chunk in stream:
            if not getattr(chunk, "choices", None):
                continue  # usage-only terminal chunk
            delta = getattr(chunk.choices[0], "delta", None)
            text = getattr(delta, "content", None) if delta else None
            if text:
                yield text
    except GroqServiceError:
        raise
    except Exception as exc:
        raise GroqServiceError(_friendly_error(exc, provider_env)) from exc


def _complete_with_client(client, prompt, provider_env, max_tokens=None,
                          effort=None):
    kwargs = _payload(prompt, max_tokens)
    kwargs["model"] = resolve_model(client, provider_env)
    _add_reasoning_effort(kwargs, effort)
    kwargs["stream"] = False

    try:
        response = client.chat.completions.create(**kwargs)
    except GroqServiceError:
        raise
    except Exception as exc:
        raise GroqServiceError(_friendly_error(exc, provider_env)) from exc

    choices = getattr(response, "choices", None)
    if not choices:
        return ""
    return getattr(getattr(choices[0], "message", None), "content", None) or ""


def stream_completion(prompt):
    """
    Stream Problem Solver output from Groq as text chunks.

    The GroqServiceError raised on failure already contains a
    user-displayable message that the Problem Solver stream generator
    forwards as a terminal ("error", ...) event — never a silent switch
    back to Ollama and never a false success.

    Yields:
        str: Non-empty content deltas, in order.

    Raises:
        GroqServiceError: On any generation/API failure.
    """
    _require_problem_solver_enabled()
    yield from _stream_with_client(
        _get_client(), prompt, "PROBLEM_SOLVER_PROVIDER"
    )


def complete(prompt):
    """
    Blocking variant used by problem_service.solve().

    Returns:
        str: Full model text ("" when the model returned no content).

    Raises:
        GroqServiceError: On any generation/API failure.
    """
    _require_problem_solver_enabled()
    return _complete_with_client(
        _get_client(), prompt, "PROBLEM_SOLVER_PROVIDER"
    )


def complete_chat(prompt):
    """
    Blocking Groq completion used by AI Chat when CHAT_PROVIDER=groq.

    Reuses the same shared helpers (client, API key, model resolution,
    payload settings and friendly error handling) as complete().

    Returns:
        str: Full model text ("" when the model returned no content).

    Raises:
        GroqServiceError: On any configuration/generation/API failure.
    """
    _require_chat_enabled()
    return _complete_with_client(_get_client(), prompt, "CHAT_PROVIDER")


def stream_chat(prompt):
    """
    Stream AI Chat output from Groq as text chunks.

    Reuses the same shared helpers (client, API key, model resolution,
    payload settings and friendly error handling) as stream_completion().

    Yields:
        str: Non-empty content deltas, in order.

    Raises:
        GroqServiceError: On any configuration/generation/API failure.
    """
    _require_chat_enabled()
    yield from _stream_with_client(_get_client(), prompt, "CHAT_PROVIDER")


# Translation output in Indian scripts is token-hungry, but a full 4096
# budget per call would exhaust small per-minute token limits.
TRANSLATION_MAX_TOKENS = 2048


class SharedLLM:
    """
    invoke()/stream() adapter so analysis, translation, drafting and
    comparison run on Groq without changing their prompts or parsing.
    Uses the same client, model, payload and error handling as above.
    """

    def __init__(self, is_translation=False):
        self.is_translation = is_translation

    def invoke(self, prompt):
        # One analysis + translation makes several calls in quick
        # succession; let the SDK wait out 429s (it honours retry-after).
        client = _get_client().with_options(max_retries=2)
        text = _complete_with_client(
            client, prompt, "AI_PROVIDER",
            max_tokens=TRANSLATION_MAX_TOKENS if self.is_translation else None,
            effort="low" if self.is_translation else None,
        )
        if not text.strip():
            raise GroqServiceError("The AI returned no content. Please try again.")
        return text

    def stream(self, prompt):
        yield from _stream_with_client(_get_client(), prompt, "AI_PROVIDER")


def reset_cached_state():
    """Test helper: drop the cached client/model so monkeypatched config
    class attributes take effect."""
    global _client, _discovered_model
    _client = None
    _discovered_model = None

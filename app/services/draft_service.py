"""
app.services.draft_service

AI drafting for the advanced document generator: turns the guided form
fields into a complete, editable document draft the user can review,
change, regenerate, and then export as PDF or DOCX.

The draft is a starting point only — every export still carries the
appropriate disclaimer, and the user stays in control of the final text
(the generated file renders exactly what is in the editor).
"""

import logging

from config import Config
from app.services.rag_service import (
    OllamaServiceError,
    _build_llm,
    _call_llm_with_resilience,
    _classify_ollama_error,
    _friendly_ollama_message,
    _llm_text,
)
from app.services import pdf_service

logger = logging.getLogger(__name__)

# Longest field value forwarded to the model (characters).
DRAFT_MAX_FIELD_CHARS = 1500

# Overall cap on accumulated field text sent in one draft request.
DRAFT_MAX_TOTAL_CHARS = 6000

# Control fields accepted by the API that must never be sent to the model.
_DRAFT_CONTROL_FIELDS = {
    "format", "content", "extended", "long", "longer", "detailed", "length",
}

# Focused standard-clause hints per document type (only the relevant hint
# is included in each prompt, avoiding unrelated examples).
_TYPE_CLAUSE_HINTS = {
    "legal_notice": (
        "party details, subject, facts, demand, compliance deadline and "
        "consequences of non-compliance"
    ),
    "nda": (
        "parties, purpose, confidential information, exclusions, term, "
        "remedies and governing law"
    ),
    "rental_agreement": (
        "parties, property, rent, security deposit, term, maintenance, "
        "utilities and termination"
    ),
    "complaint_letter": (
        "sender and recipient, subject, facts, requested resolution and "
        "closing"
    ),
    "affidavit": (
        "deponent details, declaration, verification, signature/date blocks "
        "and notary block"
    ),
}

DRAFT_PROMPT_TEMPLATE = """Draft a complete Indian legal document ({document_type_label}) using ONLY these field values:
{field_lines}

Rules:
- Start with the title in CAPITALS: {document_type_label}
- Formal plain legal English; number the sections with short headings.
- Include only the standard clauses for this type: {clause_hint}. Do not add unrelated sections.
- Use field values verbatim; never invent parties, companies, jurisdictions, amounts, dates or addresses. Mark missing optional details as [insert ...].
- End with signature/date blocks where applicable.
- Do NOT include any disclaimer; the system appends it.
- Output only the document text: plain text, no markdown, no asterisks, no commentary or preamble.
"""


def _draft_budget(extended=False):
    """Return the output token budget for a standard or extended draft."""
    if extended:
        return Config.OLLAMA_DRAFT_LONG_NUM_PREDICT
    return Config.OLLAMA_DRAFT_NUM_PREDICT


def _draft_prompt(document_type, data):
    """
    Build the draft prompt from the guided form values.

    Returns:
        str: Formatted prompt, or raises ValueError for unknown types.
    """
    if document_type not in pdf_service.DOCUMENT_TYPES:
        raise ValueError(f"Unsupported document type: {document_type}")

    lines = []
    total = 0
    for field, value in (data or {}).items():
        if field in _DRAFT_CONTROL_FIELDS:
            continue
        text = str(value or "").strip()
        if not text:
            continue
        text = text[:DRAFT_MAX_FIELD_CHARS]
        lines.append(f"- {field.replace('_', ' ')}: {text}")
        total += len(text)
        if total >= DRAFT_MAX_TOTAL_CHARS:
            lines.append("(further field values omitted for length)")
            break

    return DRAFT_PROMPT_TEMPLATE.format(
        document_type_label=pdf_service.DOCUMENT_TYPES[document_type],
        clause_hint=_TYPE_CLAUSE_HINTS[document_type],
        field_lines="\n".join(lines) if lines else "- (no field values provided)",
    )


def _clean_draft(raw_response):
    """
    Strip accidental markdown fences / leading commentary some models add.

    Args:
        raw_response (str): Raw model output.

    Returns:
        str: Cleaned, non-empty draft text.

    Raises:
        OllamaServiceError: When nothing usable remains (empty draft).
    """
    draft = (raw_response or "").strip()

    if draft.startswith("```"):
        draft = draft.strip("`")
        if draft.lower().startswith("text"):
            draft = draft[4:]
        draft = draft.strip()

    if not draft:
        raise OllamaServiceError("The model returned an empty draft. Please try again.")
    return draft


def draft_document(document_type, data, extended=False):
    """
    Draft a complete document from guided form fields via the local LLM.

    Args:
        document_type (str): One of pdf_service.DOCUMENT_TYPES keys.
        data (dict): Form field values from the guided form.
        extended (bool): Use the longer output budget when explicitly requested.

    Returns:
        str: The drafted document as plain text (title first, no disclaimer).

    Raises:
        ValueError: If document_type is unknown.
        OllamaServiceError: If the local model could not be reached or
            returned a friendly error message.
    """
    if document_type not in pdf_service.DOCUMENT_TYPES:
        raise ValueError(f"Unsupported document type: {document_type}")

    prompt = _draft_prompt(document_type, data)

    def build_call(llm):
        return _llm_text(llm.invoke(prompt))

    raw_response, error_message = _call_llm_with_resilience(
        build_call, num_predict=_draft_budget(extended)
    )
    if error_message:
        raise OllamaServiceError(error_message)

    return _clean_draft(raw_response)


def stream_draft(document_type, data, extended=False):
    """
    Streaming variant of draft_document(): yields the model's tokens as
    they are generated so the browser shows live progress and reverse
    proxies/tunnels don't drop an idle connection during the multi-minute
    CPU generation.

    Yields:
        ("token", str): Chunks of draft text, in order.
        ("error", str): Friendly error message; terminal event.
        ("done", str): Full cleaned draft; terminal event, only on success.

    Raises:
        ValueError: If document_type is unknown.
    """
    prompt = _draft_prompt(document_type, data)

    llm = _build_llm(
        Config.OLLAMA_MODEL_NAME, num_predict=_draft_budget(extended)
    )

    parts = []
    try:
        for chunk in llm.stream(prompt):
            text = _llm_text(chunk)
            if text:
                parts.append(text)
                yield ("token", text)
    except Exception as exc:
        logger.warning(
            "Ollama streaming call failed during draft (model=%s, type=%s): %s",
            Config.OLLAMA_MODEL_NAME, document_type, exc,
        )
        yield ("error", _friendly_ollama_message(exc))
        return

    try:
        yield ("done", _clean_draft("".join(parts)))
    except OllamaServiceError as exc:
        yield ("error", str(exc))

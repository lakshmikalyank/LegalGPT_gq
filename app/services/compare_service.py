"""
app.services.compare_service

Document version comparison (Feature 5).

Two uploaded documents (e.g. a contract draft and its revised version)
are compared deterministically with difflib at line level, producing
grouped changes (added / removed / modified), counts and a similarity
score. The local LLM then optionally explains the significance of the
changes in plain English — but the core comparison never depends on the
model, so a model outage degrades to "diff only" instead of failing.
"""

import difflib
import logging

from config import Config
from app.services.rag_service import (
    OllamaServiceError,
    _call_llm_with_resilience,
    _llm_text,
)
from app.services.problem_service import _parse_json_response

logger = logging.getLogger(__name__)

# Maximum change entries returned (remaining are counted but not listed).
MAX_CHANGES = 200

# Maximum characters of condensed diff sent to the LLM for explanation.
EXPLAIN_MAX_CHARS = 6000

# Maximum characters of a single diff line kept in the result.
MAX_LINE_CHARS = 400

EXPLAIN_PROMPT_TEMPLATE = """You are explaining the changes between two versions of a legal
document (India) to a non-lawyer. Compare version A (the earlier document) with version B
(the later document) using ONLY the change list below — do not invent changes.

Version A: {title_a}
Version B: {title_b}

Change list (type "added" = new in B, "removed" = present in A but gone in B,
"modified" = reworded from "before" to "after"):
{change_lines}

Respond with ONLY a single valid JSON object — no markdown, no commentary. Keys:

"overall": 2-4 plain-English sentences describing how the two versions differ overall
    and whether B generally adds, removes or rewords obligations.
"significant_changes": a list of 3 to 6 objects with keys "change" (short label, e.g.
    "Liability clause reworded") and "significance" (2-3 sentences on why it may matter
    to the reader — what became broader, narrower, stricter or looser). Only include
    changes that appear in the change list. If genuinely fewer than 3 matter, include
    what exists rather than inventing any.
"recommendation": 1-2 sentences on what the reader should double-check before
    accepting version B.

Rules:
- Descriptive only: never state that a clause is valid, invalid, enforceable or
  unenforceable, and never predict who would win a dispute.
- Plain Indian English, no legalese without explanation.
"""


def get_document_text(document_id, user_id):
    """
    Full indexed text of the user's document (via the RAG store).

    Returns:
        str: Document text, or "" when nothing is indexed.
    """
    from app.services import rag_service  # local import keeps module load light

    return rag_service._get_all_document_text(document_id, user_id)


def _clean_lines(text):
    """Split text into non-empty, length-capped, whitespace-trimmed lines."""
    lines = []
    for raw in (text or "").splitlines():
        line = " ".join(raw.split())
        if not line:
            continue
        if len(line) > MAX_LINE_CHARS:
            line = line[:MAX_LINE_CHARS] + "…"
        lines.append(line)
    return lines


def compare_texts(text_a, text_b):
    """
    Deterministic line-level comparison of two documents.

    Args:
        text_a (str): Text of the earlier/first document.
        text_b (str): Text of the later/second document.

    Returns:
        dict: {
            "similarity" (int 0-100),
            "total_changes" (int),
            "counts" ({"added", "removed", "modified"}),
            "changes" (list of {"type", "before", "after"} — capped at
                MAX_CHANGES; "before"/"after" are lists of lines),
            "truncated" (bool): True when changes were capped.
        }
    """
    lines_a = _clean_lines(text_a)
    lines_b = _clean_lines(text_b)

    matcher = difflib.SequenceMatcher(a=lines_a, b=lines_b, autojunk=False)
    similarity = int(round(matcher.ratio() * 100))

    changes = []
    counts = {"added": 0, "removed": 0, "modified": 0}
    truncated = False

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue

        before = lines_a[i1:i2]
        after = lines_b[j1:j2]

        if tag == "insert":
            change_type = "added"
        elif tag == "delete":
            change_type = "removed"
        else:
            change_type = "modified"

        counts[change_type] += 1
        if len(changes) >= MAX_CHANGES:
            truncated = True
            continue

        changes.append({"type": change_type, "before": before, "after": after})

    total = sum(counts.values())
    return {
        "similarity": similarity,
        "total_changes": total,
        "counts": counts,
        "changes": changes,
        "truncated": truncated,
    }


def summarize_changes_for_llm(result, max_chars=EXPLAIN_MAX_CHARS):
    """
    Build the condensed change list text sent to the model.

    Returns:
        str: Rendered change lines (bounded by max_chars).
    """
    parts = []
    used = 0
    for change in result.get("changes", []):
        kind = change["type"]
        before = " / ".join(change["before"])[:300]
        after = " / ".join(change["after"])[:300]
        if kind == "added":
            line = f"[added] {after}"
        elif kind == "removed":
            line = f"[removed] {before}"
        else:
            line = f"[modified] before: {before} -> after: {after}"

        if used + len(line) > max_chars:
            parts.append("[additional changes omitted for length]")
            break
        parts.append(line)
        used += len(line) + 1

    return "\n".join(parts)


def explain_changes(result, title_a, title_b):
    """
    Ask the local LLM to explain the significance of the changes.

    Args:
        result (dict): Output of compare_texts().
        title_a (str): Filename/title of the first document.
        title_b (str): Filename/title of the second document.

    Returns:
        dict: {"overall", "significant_changes": [{"change",
            "significance"}], "recommendation"} — normalized.

    Raises:
        OllamaServiceError: When the model could not be reached. Callers
            treat this as "explanation unavailable", not a failed compare.
    """
    if result.get("total_changes", 0) == 0:
        return {
            "overall": "The two documents contain the same extracted text — "
                       "no differences were found.",
            "significant_changes": [],
            "recommendation": "No action needed based on the extracted text. "
                              "If the files still look different visually, "
                              "they may contain scanned images rather than text.",
        }

    prompt = EXPLAIN_PROMPT_TEMPLATE.format(
        title_a=title_a[:200],
        title_b=title_b[:200],
        change_lines=summarize_changes_for_llm(result),
    )

    def build_call(llm):
        return _llm_text(llm.invoke(prompt))

    raw_response, error_message = _call_llm_with_resilience(
        build_call, num_predict=Config.OLLAMA_JSON_NUM_PREDICT
    )
    if error_message:
        raise OllamaServiceError(error_message)

    try:
        parsed = _parse_json_response(raw_response)
    except ValueError:
        logger.warning("Comparison explanation was not valid JSON; returning partial text")
        # Salvage: use whatever text we got as the overall summary.
        text = (raw_response or "").strip()[:2000]
        return {
            "overall": text or "The model did not return a structured explanation.",
            "significant_changes": [],
            "recommendation": "",
        }

    overall = parsed.get("overall")
    overall = overall.strip() if isinstance(overall, str) and overall.strip() else ""

    significant = []
    raw_items = parsed.get("significant_changes")
    if isinstance(raw_items, list):
        for item in raw_items[:6]:
            if not isinstance(item, dict):
                continue
            change = str(item.get("change") or "").strip()
            significance = str(item.get("significance") or "").strip()
            if change and significance:
                significant.append({"change": change, "significance": significance})

    recommendation = parsed.get("recommendation")
    recommendation = (
        recommendation.strip() if isinstance(recommendation, str) else ""
    )[:800]

    return {
        "overall": overall or "Changes were detected between the two documents.",
        "significant_changes": significant,
        "recommendation": recommendation,
    }

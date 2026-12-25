"""
app.services.problem_service

Legal Problem Solver — the "next-step assistant".

Given a problem category and a plain-English description of the user's
situation, it produces a structured plan via the local Ollama LLM:
situation overview, applicable Indian laws, ordered recommended steps,
a checklist, an evidence list, escalation guidance and a disclaimer.

Design notes:
  * Category definitions carry a curated list of official Indian
    government links. These links are attached by the SYSTEM (never
    produced by the LLM), so no invented URL can reach the user. The
    verified list was checked for HTTP 200 responses on the date in
    LINKS_VERIFIED_ON; only links that passed are included.
  * The LLM is explicitly told never to output URLs.
  * All LLM output is normalized into a fixed schema so the frontend
    can render it safely regardless of what the small local model does.
"""

import json
import logging

from config import Config
from app.services import groq_service
from app.services.rag_service import (
    OllamaServiceError,
    _build_llm,
    _call_llm_with_resilience,
    _classify_ollama_error,
    _friendly_ollama_message,
    _llm_text,
)

logger = logging.getLogger(__name__)

# Maximum characters of user input forwarded to the LLM in one request.
PROBLEM_MAX_CHARS = 8000

# Minimum characters required in the problem description before we call
# the model — shorter inputs almost always lack critical facts.
MIN_DESCRIPTION_CHARS = 40

# Date on which every OFFICIAL_LINKS URL was verified reachable (HTTP 200).
LINKS_VERIFIED_ON = "2026-10-24"


# --------------------------------------------------------------------------
# Official Indian government links (system-attached, never LLM-generated)
# --------------------------------------------------------------------------
# Every URL below was verified reachable during development (HTTP 200,
# see LINKS_VERIFIED_ON). Only verified links are ever shown to users.
OFFICIAL_LINKS = {
    "consumer_helpline": {
        "title": "National Consumer Helpline",
        "url": "https://consumerhelpline.gov.in",
        "description": "Gov.in portal to register and track consumer complaints (1915 helpline).",
    },
    "ncdrc": {
        "title": "National Consumer Disputes Redressal Commission",
        "url": "https://ncdrc.nic.in",
        "description": "Official commission site with e-filing information for consumer disputes.",
    },
    "cybercrime": {
        "title": "National Cyber Crime Reporting Portal",
        "url": "https://cybercrime.gov.in",
        "description": "Gov.in portal to report cybercrime, including financial fraud (1930 helpline).",
    },
    "digitalpolice": {
        "title": "Digital Police Citizen Services",
        "url": "https://digitalpolice.gov.in",
        "description": "Citizen portal for police-related services such as verification and complaints.",
    },
    "rbi_cms": {
        "title": "RBI Complaint Management System",
        "url": "https://cms.rbi.org.in",
        "description": "Reserve Bank of India portal to file grievances against banks and NBFCs.",
    },
    "labour": {
        "title": "Ministry of Labour & Employment",
        "url": "https://www.labour.gov.in",
        "description": "Official ministry site with labour laws and worker grievance information.",
    },
    "shebox": {
        "title": "SHe-Box (Women Workplace Harassment)",
        "url": "https://shebox.wcd.gov.in",
        "description": "Ministry of Women & Child Development portal for workplace harassment complaints.",
    },
    "wcd": {
        "title": "Ministry of Women & Child Development",
        "url": "https://wcd.gov.in",
        "description": "Official ministry site covering family welfare schemes and support services.",
    },
    "ncw": {
        "title": "National Commission for Women",
        "url": "https://www.ncw.gov.in",
        "description": "Statutory commission receiving complaints from women nationwide.",
    },
    "ecourts": {
        "title": "e-Courts Case Status",
        "url": "https://services.ecourts.gov.in",
        "description": "Official case-status search across district courts in India.",
    },
    "legalaffairs": {
        "title": "Department of Legal Affairs",
        "url": "https://www.legalaffairs.gov.in",
        "description": "Ministry of Law & Justice site with legal information and citizen services.",
    },
    "indiacode": {
        "title": "India Code — Laws of India",
        "url": "https://www.indiacode.nic.in",
        "description": "Official repository of central and state legislation in force.",
    },
    "ipindia": {
        "title": "IP India (Patents, Trademarks & Designs)",
        "url": "https://ipindia.gov.in",
        "description": "Controller General of Patents, Designs & Trade Marks — filings and searches.",
    },
    "indiagov": {
        "title": "National Portal of India",
        "url": "https://www.india.gov.in",
        "description": "Gateway to official government services, directories and portals.",
    },
}


# --------------------------------------------------------------------------
# Problem categories (guided selection)
# --------------------------------------------------------------------------
# Each category embeds its verified links and a short "hint" telling the
# model which parts of the guidance to prioritise.
CATEGORIES = {
    "consumer": {
        "label": "Consumer Complaint",
        "description": "Defective product, deficient service, hidden charges or unfair trade practice.",
        "links": ["consumer_helpline", "ncdrc"],
        "hint": "Prioritise the consumer grievance route: seller/company complaint first, "
                "then the District Consumer Commission, with limitation periods in mind.",
    },
    "cyber": {
        "label": "Cyber Crime / Online Fraud",
        "description": "Online financial fraud, hacking, impersonation, blackmail or data misuse.",
        "links": ["cybercrime", "digitalpolice"],
        "hint": "Prioritise immediate reporting (1930/cybercrime.gov.in), money-trail preservation "
                "and bank intimation, since speed matters most in cyber financial fraud.",
    },
    "banking": {
        "label": "Banking / Loan / Debt Issue",
        "description": "Loan recovery harassment, wrong debit, account freeze, card or NBFC disputes.",
        "links": ["rbi_cms", "legalaffairs"],
        "hint": "Prioritise the bank's grievance-officer ladder first, then the RBI CMS escalation "
                "path, and mention the RBI fair-practice rules for recovery conduct.",
    },
    "employment": {
        "label": "Workplace / Salary / Labour Issue",
        "description": "Unpaid salary, wrongful termination, unsafe work or workplace harassment.",
        "links": ["labour", "shebox", "indiacode"],
        "hint": "Prioritise the internal complaint/grievance channel, then the appropriate labour "
                "authority or commission, with notice-period and documentation angles covered.",
    },
    "family": {
        "label": "Family / Marriage / Matrimonial",
        "description": "Marriage, divorce, maintenance, custody, dowry or domestic-harassment matters.",
        "links": ["wcd", "ncw", "ecourts"],
        "hint": "Prioritise safety and maintenance concerns, mention Family Court and mediation "
                "routes, and note protection orders (e.g. Section 144 CrPC-style reliefs) where relevant.",
    },
    "property": {
        "label": "Property / Landlord–Tenant Dispute",
        "description": "Rent, eviction, deposit recovery, land or ownership disagreements.",
        "links": ["legalaffairs", "ecourts", "indiacode"],
        "hint": "Prioritise written notice and rent-authority/civil-court routes under the applicable "
                "state tenancy law, and stress document collection (lease, receipts, notices).",
    },
    "police": {
        "label": "Police Complaint / FIR / Bail",
        "description": "FIR registration refusal, police conduct, arrest or anticipatory-bail questions.",
        "links": ["digitalpolice", "ecourts"],
        "hint": "Prioritise lawful escalation for FIR refusal (Magistrate complaint route), "
                "case-status tracking and contacting a qualified advocate promptly for bail matters.",
    },
    "ip": {
        "label": "Trademark / Copyright / Patent",
        "description": "Brand-name copying, content theft, licensing or registration questions.",
        "links": ["ipindia", "indiacode"],
        "hint": "Prioritise evidence of use/creation, registration status checks and takedown/"
                "cease-and-desist options before litigation.",
    },
    "general": {
        "label": "Other Legal Question",
        "description": "Anything that does not fit the categories above.",
        "links": ["indiagov", "legalaffairs", "indiacode"],
        "hint": "Identify the most likely area of law, give balanced general steps and be explicit "
                "about what needs a qualified advocate.",
    },
}


PROBLEM_PROMPT_TEMPLATE = """You are a legal problem solver helping a user in India work out
practical next steps for a legal problem. Give general informational guidance only — this is
NOT legal advice and must never promise a particular outcome.

Problem category: {category_label}
Category guidance: {category_hint}
State/territory (may be empty): {state}
Key dates/deadlines mentioned (may be empty): {key_dates}
What the user wants to achieve (may be empty): {goal}

User's description of the problem:
{description}

Respond with ONLY a single valid JSON object — no markdown, no code fences, no text before
or after it. The object must have exactly these keys:

"needs_more_info": true or false. Set true ONLY when critical facts are missing (what
    happened, when, who was involved, or what the user wants); otherwise false.
"missing_information": a list of short, specific questions that would fill those gaps.
    Empty list when needs_more_info is false.
"situation_overview": 2-4 sentences in plain English restating the situation and the
    central legal issue, understandable by a non-lawyer.
"applicable_laws": a list of 2-5 objects with keys "law" and "relevance". Use only real
    Indian laws currently in force (for example: Consumer Protection Act 2019, Information
    Technology Act 2000, Indian Contract Act 1872, Bharatiya Nyaya Sanhita 2023, Bharatiya
    Nagarik Suraksha Sanhita 2023, Protection of Women from Domestic Violence Act 2005,
    Specific Relief Act 1963, relevant state tenancy/rent acts). Never invent a law,
    section number or case citation.
"recommended_steps": a list of 4-7 objects with keys "step" (an integer starting at 1),
    "action" (a short imperative title), "detail" (2-3 sentences of concrete how-to) and
    "timeline" (a short phrase such as "Immediately", "Within 7 days", "Before filing suit").
    Order them so the cheapest/fastest remedy that must happen first comes first.
"checklist": a list of 4-8 short actionable items the user can tick off.
"evidence_needed": a list of 3-8 documents, records or screenshots the user should collect
    or preserve now, before anything is destroyed or overwritten.
"escalation": 2-4 sentences on when and how to escalate — consulting a qualified advocate,
    free legal aid through the District Legal Services Authority (NALSA), or the relevant
    regulator/helpline for the category.
"disclaimer": one sentence stating this is AI-generated general information, not legal
    advice, and that a qualified lawyer should be consulted for the user's specific case.

Rules:
- India-focused; plain Indian English; no legalese without explanation.
- Never output URLs, website addresses or links of any kind — official verified links are
  added separately by the system.
- If needs_more_info is true, still fill every other key with your best-effort guidance
  based on what is known, so the answer is useful immediately.
- Do not speculate about guilt, validity, enforceability or who will win; describe options
  and risks instead.
"""

_EMPTY_PROBLEM_PLAN = {
    "needs_more_info": True,
    "missing_information": [
        "Please describe your situation in more detail and try again."
    ],
    "situation_overview": "Guidance could not be generated for this description.",
    "applicable_laws": [],
    "recommended_steps": [],
    "checklist": [],
    "evidence_needed": [],
    "escalation": (
        "For advice specific to your situation, please consult a qualified "
        "advocate or your local District Legal Services Authority (NALSA)."
    ),
    "disclaimer": (
        "This is AI-generated general information, not legal advice. "
        "Please consult a qualified lawyer for your specific situation."
    ),
}


def get_category(category_key):
    """
    Look up a problem category.

    Args:
        category_key (str): Key from CATEGORIES, e.g. "consumer".

    Returns:
        dict: {"label", "description", "hint", "links"}.

    Raises:
        ValueError: If the category key is unknown.
    """
    category = CATEGORIES.get(category_key)
    if category is None:
        raise ValueError(f"Unknown problem category: {category_key}")
    links = [OFFICIAL_LINKS[name] for name in category["links"]]
    return {
        "label": category["label"],
        "description": category["description"],
        "hint": category.get("hint", ""),
        "links": links,
    }


def _parse_json_response(raw_text):
    """
    Parse the LLM's JSON reply into a dict.

    Strips markdown code fences, and as a fallback extracts the outermost
    {...} block (some small models prepend commentary despite instructions).

    Args:
        raw_text (str): Raw model output.

    Returns:
        dict: Parsed object.

    Raises:
        ValueError: If no valid JSON object can be extracted.
    """
    cleaned = (raw_text or "").strip()

    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()

    candidates = [cleaned]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if 0 <= start < end:
        candidates.append(cleaned[start:end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(parsed, dict):
            return parsed

    # Last resort: the reply was cut off mid-object (token limit reached).
    # Recover every complete field generated so far instead of discarding
    # the whole plan.
    if start >= 0:
        repaired = _repair_truncated_json(cleaned[start:])
        if repaired:
            return repaired

    raise ValueError("LLM response was not a valid JSON object")


def _repair_truncated_json(text):
    """
    Recover a usable dict from a JSON object that was cut off mid-output.

    Walks the text tracking strings and open brackets, then tries to close
    the structure at progressively earlier safe cut points (after a comma,
    or after a closed value) until it parses.

    Returns:
        dict | None: The recovered object, or None when nothing usable.
    """
    stack = []
    in_string = False
    escaped = False
    cuts = []  # (index to keep up to, closers needed at that point)
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if stack:
                stack.pop()
            cuts.append((i + 1, "".join(reversed(stack))))
        elif ch == ",":
            cuts.append((i, "".join(reversed(stack))))

    for index, closers in reversed(cuts[-60:]):
        try:
            parsed = json.loads(text[:index].rstrip().rstrip(",") + closers)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(parsed, dict) and parsed:
            return parsed
    return None


def _as_str_list(value, limit):
    """Coerce a value into a list of trimmed strings capped at `limit`."""
    if not isinstance(value, list):
        return []
    items = []
    for item in value:
        if isinstance(item, dict):
            # Some models wrap list items in objects; prefer the most
            # text-like field rather than dropping the content entirely.
            item = item.get("text") or item.get("item") or item.get("action") or ""
        if not isinstance(item, str):
            continue
        text = item.strip()
        if text:
            items.append(text)
        if len(items) >= limit:
            break
    return items


def _as_obj_list(value, required_key, limit):
    """Coerce a value into a list of dicts carrying `required_key`."""
    if not isinstance(value, list):
        return []
    items = []
    for entry in value:
        if not isinstance(entry, dict):
            continue
        primary = entry.get(required_key)
        if not isinstance(primary, str) or not primary.strip():
            continue
        items.append(entry)
        if len(items) >= limit:
            break
    return items


def _normalize(data):
    """
    Normalize parsed LLM output into the fixed plan schema the frontend
    renders, coercing types and capping list sizes so a small model's
    quirks can never break the UI.

    Args:
        data (dict): Raw parsed JSON from the model.

    Returns:
        dict: Fully-typed plan object (keys of _EMPTY_PROBLEM_PLAN).
    """
    plan = dict(_EMPTY_PROBLEM_PLAN)

    plan["needs_more_info"] = bool(data.get("needs_more_info", False))
    plan["missing_information"] = _as_str_list(data.get("missing_information"), 8)
    if plan["needs_more_info"] and not plan["missing_information"]:
        plan["missing_information"] = [
            "Could you add the key dates, people involved and what outcome you want?"
        ]

    overview = data.get("situation_overview")
    plan["situation_overview"] = (
        overview.strip() if isinstance(overview, str) and overview.strip()
        else _EMPTY_PROBLEM_PLAN["situation_overview"]
    )[:2000]

    plan["applicable_laws"] = [
        {
            "law": str(entry.get("law", "")).strip(),
            "relevance": str(entry.get("relevance", "")).strip(),
        }
        for entry in _as_obj_list(data.get("applicable_laws"), "law", 6)
        if str(entry.get("law", "")).strip()
    ]

    steps = _as_obj_list(data.get("recommended_steps"), "action", 8)
    plan["recommended_steps"] = [
        {
            "step": i + 1,
            "action": str(entry.get("action", "")).strip(),
            "detail": str(entry.get("detail", "") or "").strip(),
            "timeline": str(entry.get("timeline", "") or "").strip(),
        }
        for i, entry in enumerate(steps)
    ]

    plan["checklist"] = _as_str_list(data.get("checklist"), 12)
    plan["evidence_needed"] = _as_str_list(data.get("evidence_needed"), 12)

    escalation = data.get("escalation")
    plan["escalation"] = (
        escalation.strip() if isinstance(escalation, str) and escalation.strip()
        else _EMPTY_PROBLEM_PLAN["escalation"]
    )[:1500]

    disclaimer = data.get("disclaimer")
    plan["disclaimer"] = (
        disclaimer.strip() if isinstance(disclaimer, str) and disclaimer.strip()
        else _EMPTY_PROBLEM_PLAN["disclaimer"]
    )[:500]

    return plan


def _problem_prompt(category, description, state="", key_dates="", goal=""):
    """
    Build the problem-solver prompt for a category dict from get_category().

    Args:
        category (dict): Category descriptor {"label", "hint", ...}.
        description (str): Plain-English description of the situation.
        state (str, optional): Indian state/territory (context only).
        key_dates (str, optional): Known dates or deadlines.
        goal (str, optional): What the user wants to achieve.

    Returns:
        str: The fully formatted prompt for the local LLM.
    """
    return PROBLEM_PROMPT_TEMPLATE.format(
        category_label=category["label"],
        category_hint=category["hint"],
        state=(state or "").strip()[:200],
        key_dates=(key_dates or "").strip()[:300],
        goal=(goal or "").strip()[:500],
        description=(description or "").strip()[:PROBLEM_MAX_CHARS],
    )


def _build_plan(category_key, category, raw_response):
    """
    Turn the model's raw reply into the normalized plan dict.

    An unparseable reply degrades to the empty fallback plan (which still
    carries the verified links and disclaimer) instead of failing the
    whole request.
    """
    try:
        parsed = _parse_json_response(raw_response)
    except ValueError:
        # Keep the empty plan (rather than crashing) so the user still
        # receives links and a disclaimer; flag that we need more info so
        # the UI invites a retry with a fuller description.
        logger.warning(
            "Problem solver received unparseable model output for category=%s",
            category_key,
        )
        parsed = dict(_EMPTY_PROBLEM_PLAN)

    plan = _normalize(parsed)
    plan["category"] = category_key
    plan["category_label"] = category["label"]
    plan["verified_links"] = category["links"]
    plan["links_verified_on"] = LINKS_VERIFIED_ON
    return plan


def solve(category_key, description, state="", key_dates="", goal=""):
    """
    Generate a structured next-step plan for the user's legal problem.

    Args:
        category_key (str): A key from CATEGORIES.
        description (str): Plain-English description of the situation.
        state (str, optional): Indian state/territory (context only).
        key_dates (str, optional): Known dates or deadlines.
        goal (str, optional): What the user wants to achieve.

    Returns:
        dict: Normalized plan plus "category", "category_label",
            "verified_links" (system-attached, official domains only)
            and "links_verified_on".

    Raises:
        ValueError: If the category is unknown or the model's reply could
            not be parsed as JSON.
        OllamaServiceError: If the local model could not be reached or
            returned a friendly error (rate limit, model missing, etc.).
    """
    category = get_category(category_key)

    prompt = _problem_prompt(category, description, state, key_dates, goal)

    if groq_service.is_enabled():
        # Cloud path (Problem Solver ONLY — all other AI features stay on
        # Ollama). GroqServiceError subclasses OllamaServiceError, so the
        # route's existing 502/friendly-message handling covers it.
        raw_response = groq_service.complete(prompt)
        if not (raw_response or "").strip():
            raise OllamaServiceError(
                "The AI returned no content for your problem. Please try again."
            )
        return _build_plan(category_key, category, raw_response)

    def build_call(llm):
        return _llm_text(llm.invoke(prompt))

    raw_response, error_message = _call_llm_with_resilience(
        build_call, num_predict=Config.OLLAMA_PROBLEM_NUM_PREDICT
    )
    if error_message:
        raise OllamaServiceError(error_message)

    return _build_plan(category_key, category, raw_response)


def stream_solve(category_key, description, state="", key_dates="", goal=""):
    """
    Streaming variant of solve(): same prompt, same normalization, but the
    model's tokens are yielded as they are generated.

    This keeps bytes flowing to the browser continuously, so long local
    generations (a full plan can take 1-2 minutes on a CPU-only box with
    the 3B model) no longer look like a dead request — and reverse
    proxies/tunnels in front of the app do not time out an idle
    connection mid-response.

    Yields:
        ("token", str): One chunk of raw model output, in order.
        ("error", str): Friendly user-displayable error; final event, the
            caller must stop consuming after this.
        ("done", dict): The normalized plan (same shape as solve());
            final event; yielded only when no error occurred.

    Raises:
        ValueError: If the category is unknown.
    """
    category = get_category(category_key)
    prompt = _problem_prompt(category, description, state, key_dates, goal)

    parts = []
    if groq_service.is_enabled():
        # Cloud path (Problem Solver ONLY).
        try:
            for text in groq_service.stream_completion(prompt):
                parts.append(text)
                yield ("token", text)
        except groq_service.GroqServiceError as exc:
            logger.warning("Groq streaming failed during problem solve: %s", exc)
            yield ("error", str(exc))
            return
    else:
        # Local Ollama/Qwen path (default, unchanged).
        llm = _build_llm(
            Config.OLLAMA_MODEL_NAME, num_predict=Config.OLLAMA_PROBLEM_NUM_PREDICT
        )
        try:
            for chunk in llm.stream(prompt):
                text = _llm_text(chunk)
                if text:
                    parts.append(text)
                    yield ("token", text)
        except Exception as exc:
            logger.warning(
                "Ollama streaming call failed (model=%s, category=%s): %s",
                Config.OLLAMA_MODEL_NAME, _classify_ollama_error(exc), exc,
            )
            yield ("error", _friendly_ollama_message(exc))
            return

    # An interrupted/empty stream must never be persisted as a (useless)
    # fallback plan — surface a clear error instead.
    if not any(p.strip() for p in parts):
        yield ("error", "The AI returned no content for your problem. Please try again.")
        return

    plan = _build_plan(category_key, category, "".join(parts))
    yield ("done", plan)

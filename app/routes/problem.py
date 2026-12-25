"""
app/routes/problem.py

Legal Problem Solver blueprint: guided category → structured next-step
plan from the local LLM, with per-user history.
"""

import json
import logging

from flask import (
    Blueprint, Response, jsonify, render_template, request,
    stream_with_context,
)
from flask_login import login_required, current_user

from app import db
from app.models import ProblemSolve
from app.services import problem_service

problem_bp = Blueprint("problem", __name__)
logger = logging.getLogger(__name__)

# Longest description accepted from the client (characters).
MAX_DESCRIPTION_CHARS = 6000


@problem_bp.route("/problem-solver")
@login_required
def problem_page():
    """Render the guided Legal Problem Solver page with recent history."""
    recent = (
        ProblemSolve.query.filter_by(user_id=current_user.id)
        .order_by(ProblemSolve.created_at.desc())
        .limit(10)
        .all()
    )
    return render_template(
        "problem.html",
        categories=problem_service.CATEGORIES,
        recent_solves=recent,
        min_chars=problem_service.MIN_DESCRIPTION_CHARS,
        groq_enabled=problem_service.groq_service.is_enabled(),
    )


def _validated_payload():
    """
    Read and validate the JSON body the frontend sends.

    Returns:
        tuple: (payload_dict, None) when valid, or (None, response) with a
            ready-to-return error (jsonify body, status code) otherwise.
        payload_dict has keys: category, description, state, key_dates, goal.
    """
    data = request.get_json(silent=True) or {}

    category = str(data.get("category") or "").strip()
    description = str(data.get("description") or "").strip()
    state = str(data.get("state") or "").strip()
    key_dates = str(data.get("key_dates") or "").strip()
    goal = str(data.get("goal") or "").strip()

    if category not in problem_service.CATEGORIES:
        return None, (
            jsonify(
                {"success": False,
                 "message": "Please choose one of the listed problem categories."}
            ),
            400,
        )

    if len(description) < problem_service.MIN_DESCRIPTION_CHARS:
        return None, (
            jsonify(
                {
                    "success": False,
                    "message": "Please describe your situation in at least "
                    f"{problem_service.MIN_DESCRIPTION_CHARS} characters so the guidance "
                    "can be relevant (what happened, when, and who was involved).",
                }
            ),
            400,
        )

    description = description[:MAX_DESCRIPTION_CHARS]
    return (
        {
            "category_key": category,
            "description": description,
            "state": state,
            "key_dates": key_dates,
            "goal": goal,
        },
        None,
    )


def _persist_plan(category, description, result):
    """
    Save a generated plan in the requesting user's history.

    Returns:
        tuple: (solve_id or None, created_at ISO string or None). A
            persistence failure rolls back and is logged, but never fails
            the response the user is reading.
    """
    record = ProblemSolve(
        user_id=current_user.id,
        category=category,
        description=description,
        result_json=json.dumps(result),
    )
    try:
        db.session.add(record)
        db.session.commit()
        return record.id, record.created_at.isoformat()
    except Exception:
        db.session.rollback()
        logger.exception("Failed to save problem solve for user_id=%s", current_user.id)
        return None, None


@problem_bp.route("/problem-solver/solve", methods=["POST"])
@login_required
def solve():
    """
    Generate a structured next-step plan for the submitted problem.

    Body (JSON): {category, description, state?, key_dates?, goal?}

    Returns the plan with system-attached verified official links, and
    stores it in the user's history (user-scoped).
    """
    payload, error = _validated_payload()
    if error:
        return error

    try:
        result = problem_service.solve(**payload)
    except problem_service.OllamaServiceError as exc:
        # Friendly, specific reason from the local Ollama integration
        # (model missing, network error, rate limit, ...).
        logger.error("Ollama error during problem solve: %s", exc)
        return jsonify({"success": False, "message": str(exc)}), 502
    except ValueError as exc:
        logger.warning("Problem solver input/parse issue: %s", exc)
        return jsonify(
            {
                "success": False,
                "message": "The AI response could not be processed. Please try again.",
            }
        ), 502
    except Exception as exc:
        logger.exception("Problem solver failed for user_id=%s", current_user.id)
        return jsonify(
            {
                "success": False,
                "message": "Guidance generation failed (%s). Check the server log for details."
                % type(exc).__name__,
            }
        ), 500

    solve_id, created_at = _persist_plan(payload["category_key"], payload["description"], result)

    logger.info(
        "Problem solved: user_id=%s category=%s solve_id=%s",
        current_user.id, payload["category_key"], solve_id,
    )
    return jsonify(
        {
            "success": True,
            "result": result,
            "solve_id": solve_id,
            "created_at": created_at,
        }
    )


@problem_bp.route("/problem-solver/solve/stream", methods=["POST"])
@login_required
def solve_stream():
    """
    Streaming variant of solve(): emits NDJSON events (one JSON object per
    line) as the local model generates, so the browser shows live progress
    and idle timers in reverse proxies/tunnels don't kill the response:

        {"event": "token", "data": "..."}   model output chunks
        {"event": "error", "message": ...}  terminal failure
        {"event": "done", "result": {...}, "solve_id": n, "created_at": ...}

    The finished plan is persisted to the user's history exactly like the
    non-streaming route before "done" is emitted.
    """
    payload, error = _validated_payload()
    if error:
        return error

    category = payload["category_key"]
    description = payload["description"]

    logger.info(
        "Problem solve (streaming) started: user_id=%s category=%s",
        current_user.id, category,
    )

    def generate():
        yield json.dumps({"event": "start"}) + "\n"
        plan = None
        for kind, value in problem_service.stream_solve(
            category_key=category,
            description=description,
            state=payload["state"],
            key_dates=payload["key_dates"],
            goal=payload["goal"],
        ):
            if kind == "token":
                yield json.dumps({"event": "token", "data": value}) + "\n"
            elif kind == "error":
                logger.error("Ollama streaming error during problem solve: %s", value)
                yield json.dumps({"event": "error", "message": value}) + "\n"
                return
            else:
                plan = value

        if plan is None:
            yield json.dumps(
                {"event": "error",
                 "message": "Guidance generation failed. Please try again."}
            ) + "\n"
            return

        solve_id, created_at = _persist_plan(category, description, plan)
        logger.info(
            "Problem solved (streaming): user_id=%s category=%s solve_id=%s",
            current_user.id, category, solve_id,
        )
        yield json.dumps(
            {
                "event": "done",
                "result": plan,
                "solve_id": solve_id,
                "created_at": created_at,
            }
        ) + "\n"

    response = Response(stream_with_context(generate()), mimetype="application/x-ndjson")
    response.headers["Cache-Control"] = "no-cache"
    response.headers["X-Accel-Buffering"] = "no"  # disable proxy buffering
    return response


@problem_bp.route("/problem-solver/history/<int:solve_id>")
@login_required
def get_history(solve_id):
    """Fetch one previously saved plan from the current user's history."""
    record = ProblemSolve.query.filter_by(
        id=solve_id, user_id=current_user.id
    ).first()
    if record is None:
        return jsonify({"success": False, "message": "Not found."}), 404

    try:
        result = json.loads(record.result_json)
    except (json.JSONDecodeError, ValueError):
        return jsonify(
            {"success": False, "message": "This saved plan could not be read."}
        ), 500

    return jsonify(
        {
            "success": True,
            "result": result,
            "category": record.category,
            "description": record.description,
            "created_at": record.created_at.isoformat(),
        }
    )

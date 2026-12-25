"""
app/routes/legal.py

Dashboard, legal document generation, advocate search, document
emailing, and admin panel blueprint.
"""

import json
import os
import logging

from flask import (
    Blueprint,
    Response,
    render_template,
    request,
    jsonify,
    current_app,
    send_from_directory,
    stream_with_context,
    abort,
)
from flask_login import login_required, current_user

from app import db
from app.models import User, Document, ChatHistory, GeneratedDocument, Advocate, AdminLog
from app.services import pdf_service, email_service, draft_service

legal_bp = Blueprint("legal", __name__)
logger = logging.getLogger(__name__)


def _admin_required():
    """Abort with 403 if the current user is not an admin."""
    if not current_user.is_admin:
        abort(403)


def _log_admin_action(action, target, detail=""):
    """
    Record an administrative operation in the audit trail.

    The acting admin's username is snapshotted so the log stays readable
    even if that admin account is later deleted. Logging failures never
    break the operation itself — they're reported via the app logger.

    Args:
        action (str): Machine action key, e.g. "user.status_change".
        target (str): Human-readable description of the affected object.
        detail (str, optional): Extra context (e.g. "active -> deactivated").
    """
    try:
        db.session.add(
            AdminLog(
                admin_id=current_user.id,
                admin_username=current_user.username,
                action=action,
                target=target[:200],
                detail=detail or None,
            )
        )
        db.session.commit()
    except Exception:
        db.session.rollback()
        logger.exception("Failed to write admin audit log for action=%s", action)


def _active_admin_count(exclude_user_id=None):
    """
    Count active admin accounts, optionally excluding one user.

    Args:
        exclude_user_id (int, optional): A user to leave out of the count.

    Returns:
        int: Number of active admins (after the optional exclusion).
    """
    query = User.query.filter_by(is_admin=True, active=True)
    if exclude_user_id is not None:
        query = query.filter(User.id != exclude_user_id)
    return query.count()


def _would_leave_no_active_admin(user_id, user):
    """
    Decide whether demoting/deactivating/deleting `user` would remove the
    platform's last active administrator (the last-admin safeguard).

    Args:
        user_id (int): ID of the user being changed.
        user (User): The user row being changed.

    Returns:
        bool: True when this user is currently an active admin and no
        other active admin would remain.
    """
    if not (user.is_admin and user.active):
        return False
    return _active_admin_count(exclude_user_id=user_id) == 0


@legal_bp.route("/dashboard")
@login_required
def dashboard():
    """Render the main dashboard with stats and recent uploads."""
    document_count = Document.query.filter_by(user_id=current_user.id).count()
    generated_count = GeneratedDocument.query.filter_by(user_id=current_user.id).count()
    chat_count = ChatHistory.query.filter_by(user_id=current_user.id).count()

    recent_uploads = (
        Document.query.filter_by(user_id=current_user.id)
        .order_by(Document.upload_date.desc())
        .limit(5)
        .all()
    )

    return render_template(
        "dashboard.html",
        document_count=document_count,
        generated_count=generated_count,
        chat_count=chat_count,
        recent_uploads=recent_uploads,
    )


@legal_bp.route("/generate", methods=["GET"])
@login_required
def generate_form():
    """Render the legal document generation form page."""
    return render_template("generate.html", document_types=pdf_service.DOCUMENT_TYPES)


@legal_bp.route("/generate/<document_type>", methods=["POST"])
@login_required
def generate_document(document_type):
    """
    Generate a legal document from submitted form data.

    Body (form): guided field values plus optional
        - format: "pdf" (default) or "docx"
        - content: an AI-drafted, user-edited body. When present, the
          exported file renders exactly this text (user stays in control);
          when absent, the deterministic type template is used and the
          guided required fields are validated.
    """
    if document_type not in pdf_service.DOCUMENT_TYPES:
        return jsonify({"success": False, "message": "Unknown document type."}), 400

    form_data = request.form.to_dict()
    fmt = (form_data.get("format") or "pdf").lower()
    content = (form_data.get("content") or "").strip()

    if fmt not in ("pdf", "docx"):
        return jsonify(
            {"success": False, "message": "Format must be PDF or DOCX."}
        ), 400

    # --- Validation (before any file is written) ---
    if content:
        if len(content) < 20:
            return jsonify(
                {
                    "success": False,
                    "message": "The draft content is too short to generate a "
                    "document. Add more detail or generate a fresh AI draft.",
                }
            ), 400
    else:
        missing = pdf_service.missing_required_fields(document_type, form_data)
        if missing:
            labels = [f.replace("_", " ") for f in missing]
            return jsonify(
                {
                    "success": False,
                    "missing": missing,
                    "message": "Please fill in: " + ", ".join(labels) + ".",
                }
            ), 400

    title = pdf_service.DOCUMENT_TYPES[document_type]
    disclaimer = (
        pdf_service.AFFIDAVIT_DISCLAIMER
        if document_type == "affidavit"
        else pdf_service.STANDARD_DISCLAIMER
    )
    folder = current_app.config["GENERATED_FOLDER"]

    try:
        if content:
            # Edited draft mode: render exactly the user's text.
            if fmt == "docx":
                filename = pdf_service.generate_text_docx(
                    title, content, folder, disclaimer=disclaimer
                )
            else:
                filename = pdf_service.generate_text_pdf(
                    title, content, folder, disclaimer=disclaimer
                )
        else:
            # Template mode: deterministic per-type layout.
            if fmt == "docx":
                filename = pdf_service.generate_docx(document_type, form_data, folder)
            else:
                filename = pdf_service.generate_pdf(document_type, form_data, folder)
    except ValueError:
        return jsonify({"success": False, "message": "Unknown document type."}), 400
    except Exception:
        logger.exception("Failed to generate %s document of type %s", fmt, document_type)
        return jsonify({"success": False, "message": "Failed to generate document."}), 500

    generated_doc = GeneratedDocument(
        user_id=current_user.id,
        document_type=document_type,
        filename=filename,
        title=title,
    )
    db.session.add(generated_doc)
    db.session.commit()

    logger.info(
        "Generated %s document (id=%s, format=%s)",
        document_type, generated_doc.id, fmt,
    )
    return jsonify(
        {
            "success": True,
            "message": "Document generated successfully.",
            "document": {
                "id": generated_doc.id,
                "title": generated_doc.title,
                "format": fmt,
                "download_url": f"/generated/{generated_doc.id}/download",
            },
        }
    )


_EXTENDED_FLAG_VALUES = {"1", "true", "yes", "on", "long", "extended", "detailed", "full"}


def _requested_extended_draft(data, args=None):
    """
    Return True when the client explicitly asked for a longer draft.

    Accepts the API/UI flags `extended`, `long`, `longer`, `detailed`, or
    `length=long` in the JSON/form body or query string. The control keys
    are removed from `data` so they are never sent to the LLM prompt.
    """
    extended = False
    for key in ("extended", "long", "longer", "detailed"):
        if key in data:
            value = data.pop(key)
            if isinstance(value, str):
                if value.strip().lower() in _EXTENDED_FLAG_VALUES:
                    extended = True
            elif value:
                extended = True

    if "length" in data:
        value = data.pop("length")
        if isinstance(value, str) and value.strip().lower() in _EXTENDED_FLAG_VALUES:
            extended = True

    if args:
        for key in ("extended", "long", "longer", "detailed", "length"):
            value = args.get(key)
            if value and value.strip().lower() in _EXTENDED_FLAG_VALUES:
                extended = True

    return extended


@legal_bp.route("/generate/<document_type>/draft", methods=["POST"])
@login_required
def draft_document(document_type):
    """
    Draft a complete, editable document from the guided field values
    using the local LLM. The client shows the returned text in an
    editor; nothing is saved server-side at this step.

    Body (JSON or form): guided field values, plus optional
        - extended / long: true to request the longer output budget.
    """
    if document_type not in pdf_service.DOCUMENT_TYPES:
        return jsonify({"success": False, "message": "Unknown document type."}), 400

    data = request.get_json(silent=True) or request.form.to_dict()
    data.pop("format", None)
    data.pop("content", None)
    extended = _requested_extended_draft(data, request.args)

    missing = pdf_service.missing_required_fields(document_type, data)
    if missing:
        labels = [f.replace("_", " ") for f in missing]
        return jsonify(
            {
                "success": False,
                "missing": missing,
                "message": "Please fill in: " + ", ".join(labels) + ".",
            }
        ), 400

    try:
        if extended:
            draft = draft_service.draft_document(document_type, data, extended=True)
        else:
            draft = draft_service.draft_document(document_type, data)
    except draft_service.OllamaServiceError as exc:
        logger.error("Ollama error during draft for type %s: %s", document_type, exc)
        return jsonify({"success": False, "message": str(exc)}), 502
    except ValueError:
        return jsonify({"success": False, "message": "Unknown document type."}), 400
    except Exception as exc:
        logger.exception("Drafting failed for type %s", document_type)
        return jsonify(
            {
                "success": False,
                "message": "Drafting failed (%s). Check the server log for details."
                % type(exc).__name__,
            }
        ), 500

    return jsonify({"success": True, "draft": draft})


@legal_bp.route("/generate/<document_type>/draft/stream", methods=["POST"])
@login_required
def draft_document_stream(document_type):
    """
    Streaming variant of draft_document(): NDJSON events (one JSON object
    per line) so the browser shows live drafting progress:

        {"event": "token", "data": "..."}   draft text chunks
        {"event": "error", "message": ...}  terminal failure
        {"event": "done", "draft": "..."}   full cleaned draft

    Optional `extended` / `long` flag requests the longer output budget.
    """
    if document_type not in pdf_service.DOCUMENT_TYPES:
        return jsonify({"success": False, "message": "Unknown document type."}), 400

    data = request.get_json(silent=True) or request.form.to_dict()
    data.pop("format", None)
    data.pop("content", None)
    extended = _requested_extended_draft(data, request.args)

    missing = pdf_service.missing_required_fields(document_type, data)
    if missing:
        labels = [f.replace("_", " ") for f in missing]
        return jsonify(
            {
                "success": False,
                "missing": missing,
                "message": "Please fill in: " + ", ".join(labels) + ".",
            }
        ), 400

    def generate():
        yield json.dumps({"event": "start"}) + "\n"
        draft = None
        if extended:
            stream = draft_service.stream_draft(document_type, data, extended=True)
        else:
            stream = draft_service.stream_draft(document_type, data)
        for kind, value in stream:
            if kind == "token":
                yield json.dumps({"event": "token", "data": value}) + "\n"
            elif kind == "error":
                logger.error("Streaming draft error for type %s: %s", document_type, value)
                yield json.dumps({"event": "error", "message": value}) + "\n"
                return
            else:
                draft = value

        if draft is None:
            yield json.dumps(
                {"event": "error",
                 "message": "Drafting failed. Please try again."}
            ) + "\n"
            return

        logger.info("Draft streamed for type %s (user_id=%s, extended=%s)",
                    document_type, current_user.id, extended)
        yield json.dumps({"event": "done", "draft": draft}) + "\n"

    response = Response(stream_with_context(generate()), mimetype="application/x-ndjson")
    response.headers["Cache-Control"] = "no-cache"
    response.headers["X-Accel-Buffering"] = "no"
    return response


@legal_bp.route("/generated/<int:document_id>/download")
@login_required
def download_generated(document_id):
    """Download a previously generated PDF document."""
    generated_doc = GeneratedDocument.query.filter_by(
        id=document_id, user_id=current_user.id
    ).first()

    if generated_doc is None:
        abort(404)

    # Extension comes from the stored filename so DOCX exports download
    # as .docx (legacy rows all end in .pdf and keep that behaviour).
    ext = os.path.splitext(generated_doc.filename)[1] or ".pdf"

    return send_from_directory(
        current_app.config["GENERATED_FOLDER"],
        generated_doc.filename,
        as_attachment=True,
        download_name=f"{generated_doc.title.replace(' ', '_')}{ext}",
    )


@legal_bp.route("/generated/<int:document_id>/email", methods=["POST"])
@login_required
def email_generated(document_id):
    """Email a generated PDF document as an attachment."""
    generated_doc = GeneratedDocument.query.filter_by(
        id=document_id, user_id=current_user.id
    ).first()

    if generated_doc is None:
        return jsonify({"success": False, "message": "Document not found."}), 404

    data = request.get_json(silent=True) or {}
    to_email = (data.get("email") or "").strip()

    if not to_email:
        return jsonify({"success": False, "message": "Recipient email is required."}), 400

    file_path = os.path.join(
        current_app.config["GENERATED_FOLDER"], generated_doc.filename
    )
    ext = os.path.splitext(generated_doc.filename)[1] or ".pdf"

    success, message = email_service.send_email_with_attachment(
        to_email=to_email,
        subject=f"Your {generated_doc.title} from LegalGPT",
        body=(
            f"Dear User,\n\nPlease find attached your requested "
            f"{generated_doc.title}.\n\nRegards,\nLegalGPT Team"
        ),
        attachment_path=file_path,
        attachment_name=f"{generated_doc.title.replace(' ', '_')}{ext}",
    )

    if success:
        generated_doc.emailed = True
        db.session.commit()

    return jsonify({"success": success, "message": message})


@legal_bp.route("/search", methods=["GET"])
@login_required
def search_page():
    """Render the advocate search page."""
    cities = [c[0] for c in db.session.query(Advocate.city).distinct().all()]
    specializations = [
        s[0] for s in db.session.query(Advocate.specialization).distinct().all()
    ]
    return render_template(
        "search.html", cities=cities, specializations=specializations
    )


@legal_bp.route("/api/advocates", methods=["GET"])
@login_required
def search_advocates():
    """Search advocates by city, specialization, and minimum experience."""
    city = request.args.get("city", "").strip()
    specialization = request.args.get("specialization", "").strip()
    min_experience = request.args.get("min_experience", type=int)

    query = Advocate.query
    if city:
        query = query.filter(Advocate.city.ilike(f"%{city}%"))
    if specialization:
        query = query.filter(Advocate.specialization.ilike(f"%{specialization}%"))
    if min_experience is not None:
        query = query.filter(Advocate.experience_years >= min_experience)

    advocates = query.order_by(Advocate.rating.desc()).all()

    return jsonify(
        {
            "success": True,
            "advocates": [
                {
                    "id": a.id,
                    "name": a.name,
                    "city": a.city,
                    "specialization": a.specialization,
                    "experience_years": a.experience_years,
                    "phone": a.phone,
                    "email": a.email,
                    "rating": a.rating,
                }
                for a in advocates
            ],
        }
    )


@legal_bp.route("/admin")
@login_required
def admin_panel():
    """Render the admin panel with platform-wide statistics and management tools."""
    _admin_required()

    total_users = User.query.count()
    total_documents = Document.query.count()
    total_generated = GeneratedDocument.query.count()
    total_chats = ChatHistory.query.count()

    # Optional ?q= filter over username/email (case-insensitive substring).
    search_query = (request.args.get("q") or "").strip()
    user_query = User.query
    if search_query:
        pattern = f"%{search_query}%"
        user_query = user_query.filter(
            db.or_(
                User.username.ilike(pattern),
                User.email.ilike(pattern),
            )
        )
    all_users = user_query.order_by(User.created_at.desc()).all()

    all_advocates = Advocate.query.order_by(Advocate.name.asc()).all()

    active_users = User.query.filter_by(active=True).count()
    admin_count = User.query.filter_by(is_admin=True).count()
    recent_logs = (
        AdminLog.query.order_by(AdminLog.created_at.desc()).limit(15).all()
    )

    return render_template(
        "admin.html",
        total_users=total_users,
        total_documents=total_documents,
        total_generated=total_generated,
        total_chats=total_chats,
        all_users=all_users,
        all_advocates=all_advocates,
        search_query=search_query,
        active_users=active_users,
        admin_count=admin_count,
        recent_logs=recent_logs,
    )


@legal_bp.route("/api/admin/chat-history")
@login_required
def admin_chat_history():
    """Return all users' chat history for admin review."""
    _admin_required()

    history = ChatHistory.query.order_by(ChatHistory.timestamp.desc()).limit(100).all()

    _log_admin_action(
        "chat_history.view",
        f"{len(history)} chat messages reviewed",
        detail="limit=100",
    )

    return jsonify(
        {
            "success": True,
            "history": [
                {
                    "user": h.user.username,
                    "question": h.question,
                    "answer": h.answer,
                    "timestamp": h.timestamp.isoformat(),
                }
                for h in history
            ],
        }
    )


@legal_bp.route("/admin/advocates", methods=["POST"])
@login_required
def admin_create_advocate():
    """Create a new advocate directory entry."""
    _admin_required()

    data = request.form.to_dict()
    name = (data.get("name") or "").strip()
    city = (data.get("city") or "").strip()
    specialization = (data.get("specialization") or "").strip()

    if not name or not city or not specialization:
        return jsonify(
            {"success": False, "message": "Name, city, and specialization are required."}
        ), 400

    try:
        experience_years = int(data.get("experience_years") or 0)
        rating = float(data.get("rating") or 0)
    except ValueError:
        return jsonify(
            {"success": False, "message": "Experience and rating must be numbers."}
        ), 400

    advocate = Advocate(
        name=name,
        city=city,
        specialization=specialization,
        experience_years=experience_years,
        phone=(data.get("phone") or "").strip() or None,
        email=(data.get("email") or "").strip() or None,
        rating=rating,
    )
    db.session.add(advocate)
    db.session.commit()

    _log_admin_action(
        "advocate.create",
        f"{name} ({city})",
        detail=f"specialization={specialization}",
    )
    return jsonify({"success": True, "message": "Advocate added.", "id": advocate.id})


@legal_bp.route("/admin/advocates/<int:advocate_id>/update", methods=["POST"])
@login_required
def admin_update_advocate(advocate_id):
    """Update an existing advocate directory entry."""
    _admin_required()

    advocate = Advocate.query.get(advocate_id)
    if advocate is None:
        return jsonify({"success": False, "message": "Advocate not found."}), 404

    data = request.form.to_dict()
    name = (data.get("name") or "").strip()
    city = (data.get("city") or "").strip()
    specialization = (data.get("specialization") or "").strip()

    if not name or not city or not specialization:
        return jsonify(
            {"success": False, "message": "Name, city, and specialization are required."}
        ), 400

    try:
        experience_years = int(data.get("experience_years") or 0)
        rating = float(data.get("rating") or 0)
    except ValueError:
        return jsonify(
            {"success": False, "message": "Experience and rating must be numbers."}
        ), 400

    advocate.name = name
    advocate.city = city
    advocate.specialization = specialization
    advocate.experience_years = experience_years
    advocate.phone = (data.get("phone") or "").strip() or None
    advocate.email = (data.get("email") or "").strip() or None
    advocate.rating = rating
    db.session.commit()

    _log_admin_action(
        "advocate.update",
        f"{name} ({city})",
        detail=f"advocate_id={advocate_id}",
    )
    return jsonify({"success": True, "message": "Advocate updated."})


@legal_bp.route("/admin/advocates/<int:advocate_id>/delete", methods=["POST"])
@login_required
def admin_delete_advocate(advocate_id):
    """Delete an advocate directory entry."""
    _admin_required()

    advocate = Advocate.query.get(advocate_id)
    if advocate is None:
        return jsonify({"success": False, "message": "Advocate not found."}), 404

    deleted_name = advocate.name
    db.session.delete(advocate)
    db.session.commit()

    _log_admin_action("advocate.delete", deleted_name, detail=f"advocate_id={advocate_id}")
    return jsonify({"success": True, "message": "Advocate deleted."})


@legal_bp.route("/admin/users/<int:user_id>/toggle-admin", methods=["POST"])
@login_required
def admin_toggle_user_role(user_id):
    """Promote a user to admin, or demote an admin back to a regular user."""
    _admin_required()

    if user_id == current_user.id:
        return jsonify(
            {"success": False, "message": "You cannot change your own admin status."}
        ), 400

    user = User.query.get(user_id)
    if user is None:
        return jsonify({"success": False, "message": "User not found."}), 404

    # Last-admin safeguard: demoting the only active admin would leave
    # the platform unmanageable.
    if user.is_admin and _would_leave_no_active_admin(user_id, user):
        return jsonify(
            {
                "success": False,
                "message": "Cannot demote the last active admin. "
                "Promote another active user to admin first.",
            }
        ), 400

    previous = bool(user.is_admin)
    user.is_admin = not user.is_admin
    db.session.commit()

    _log_admin_action(
        "user.role_change",
        user.username,
        detail=f"{'admin' if previous else 'user'} -> {'admin' if user.is_admin else 'user'}",
    )
    return jsonify(
        {
            "success": True,
            "message": f"{user.username} is now {'an admin' if user.is_admin else 'a regular user'}.",
            "is_admin": user.is_admin,
        }
    )


@legal_bp.route("/admin/users/<int:user_id>/toggle-status", methods=["POST"])
@login_required
def admin_toggle_user_status(user_id):
    """
    Activate or deactivate a user account.

    Deactivated users cannot log in, and any session they already have
    stops resolving (the Flask-Login user loader treats them as
    anonymous), so the change takes effect immediately.
    """
    _admin_required()

    if user_id == current_user.id:
        return jsonify(
            {"success": False, "message": "You cannot deactivate your own account."}
        ), 400

    user = User.query.get(user_id)
    if user is None:
        return jsonify({"success": False, "message": "User not found."}), 404

    # Last-admin safeguard: never deactivate the only active admin
    # (deactivating regular users is always safe).
    if user.active and _would_leave_no_active_admin(user_id, user):
        return jsonify(
            {
                "success": False,
                "message": "Cannot deactivate the last active admin. "
                "Activate or promote another admin first.",
            }
        ), 400

    previous = bool(user.active)
    user.active = not user.active
    db.session.commit()

    state = "activated" if user.active else "deactivated"
    _log_admin_action(
        "user.status_change",
        user.username,
        detail=f"{'active' if previous else 'inactive'} -> "
        f"{'active' if user.active else 'inactive'}",
    )
    return jsonify(
        {
            "success": True,
            "message": f"{user.username} {state}.",
            "active": user.active,
        }
    )


@legal_bp.route("/admin/users/<int:user_id>/delete", methods=["POST"])
@login_required
def admin_delete_user(user_id):
    """Delete a user account and all of their associated data."""
    _admin_required()

    if user_id == current_user.id:
        return jsonify(
            {"success": False, "message": "You cannot delete your own account."}
        ), 400

    user = User.query.get(user_id)
    if user is None:
        return jsonify({"success": False, "message": "User not found."}), 404

    # Last-admin safeguard: never delete the only active admin.
    if _would_leave_no_active_admin(user_id, user):
        return jsonify(
            {
                "success": False,
                "message": "Cannot delete the last active admin. "
                "Promote another active user to admin first.",
            }
        ), 400

    username = user.username
    db.session.delete(user)
    db.session.commit()

    _log_admin_action("user.delete", username, detail=f"user_id={user_id}")
    return jsonify({"success": True, "message": f"{username} deleted."})
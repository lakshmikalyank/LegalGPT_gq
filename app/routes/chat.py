"""
app/routes/chat.py

Document upload and AI chat (RAG) blueprint.
"""

import os
import json
import logging

from flask import (
    Blueprint,
    Response,
    current_app,
    jsonify,
    render_template,
    request,
    stream_with_context,
)
from flask_login import login_required, current_user
from werkzeug.utils import secure_filename

from app import db
from app.models import Document, ChatHistory, AnalysisCache
from app.services import rag_service

chat_bp = Blueprint("chat", __name__)
logger = logging.getLogger(__name__)


def _allowed_file(filename):
    """Check whether a filename has an allowed extension."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return ext in current_app.config["ALLOWED_EXTENSIONS"]


_SIGNATURES = {
    "pdf": (b"%PDF",),
    "docx": (b"PK\x03\x04",),
    "jpg": (b"\xff\xd8\xff",),
    "jpeg": (b"\xff\xd8\xff",),
    "png": (b"\x89PNG\r\n\x1a\n",),
}


def _content_matches_extension(file_path, ext):
    """Verify the file's leading bytes match its claimed extension."""
    with open(file_path, "rb") as fh:
        head = fh.read(8)
    return any(head.startswith(sig) for sig in _SIGNATURES.get(ext, ()))


@chat_bp.route("/chat", methods=["GET"])
@login_required
def chat_page():
    """Render the chat interface with the user's document list."""
    documents = (
        Document.query.filter_by(user_id=current_user.id)
        .order_by(Document.upload_date.desc())
        .all()
    )
    return render_template("chat.html", documents=documents)


@chat_bp.route("/uploads", methods=["GET"])
@login_required
def uploads_page():
    """Render the document management page with paginated uploads."""
    page = request.args.get("page", 1, type=int)
    per_page = current_app.config["DOCUMENTS_PER_PAGE"]

    pagination = (
        Document.query.filter_by(user_id=current_user.id)
        .order_by(Document.upload_date.desc())
        .paginate(page=page, per_page=per_page, error_out=False)
    )

    return render_template("uploads.html", pagination=pagination, documents=pagination.items)


def _cleanup_failed_upload(document_id, file_path, remove_embeddings=False):
    """
    Best-effort cleanup after a document upload fails processing.

    Removes any partially indexed embeddings (when requested), the
    Document row, and the saved upload file so a failed upload never
    leaves an orphaned document/row behind.
    """
    if remove_embeddings:
        try:
            rag_service.delete_document_embeddings(document_id)
        except Exception:
            logger.exception(
                "Best-effort embedding cleanup failed for document_id=%s",
                document_id,
            )

    try:
        document = db.session.get(Document, document_id)
        if document is not None:
            db.session.delete(document)
            db.session.commit()
    except Exception:
        db.session.rollback()
        logger.exception(
            "Failed to remove document row document_id=%s after upload failure",
            document_id,
        )

    try:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)
    except OSError:
        logger.exception("Failed to remove uploaded file %s", file_path)


@chat_bp.route("/upload", methods=["POST"])
@login_required
def upload_document():
    """
    Handle document upload: save file, extract text, chunk, embed,
    and store the resulting vectors in ChromaDB.

    Extraction failures, embedding-model failures, embedding-generation
    failures and vector-index failures are handled separately so the
    client gets an accurate message/status and the server log records the
    failing stage.
    """
    if "file" not in request.files:
        return jsonify({"success": False, "message": "No file part in request."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"success": False, "message": "No file selected."}), 400

    if not _allowed_file(file.filename):
        return jsonify(
            {"success": False, "message": "Only PDF, DOCX and JPG/JPEG files are allowed."}
        ), 400

    original_filename = file.filename
    ext = original_filename.rsplit(".", 1)[-1].lower()
    safe_name = secure_filename(original_filename)
    stored_filename = f"user{current_user.id}_{os.urandom(4).hex()}_{safe_name}"

    upload_folder = current_app.config["UPLOAD_FOLDER"]
    file_path = os.path.join(upload_folder, stored_filename)
    file.save(file_path)
    file_size = os.path.getsize(file_path)

    if file_size == 0 or not _content_matches_extension(file_path, ext):
        os.remove(file_path)
        message = (
            "The uploaded file is empty."
            if file_size == 0
            else "The file's contents do not match its extension. "
            "Upload a genuine PDF, DOCX or JPG/JPEG file."
        )
        return jsonify({"success": False, "message": message}), 400

    user_id = current_user.id
    document = Document(
        user_id=user_id,
        filename=stored_filename,
        original_filename=original_filename,
        file_type=ext,
        file_size=file_size,
        processed=False,
    )
    db.session.add(document)
    db.session.commit()
    document_id = document.id

    # ------------------------------------------------------------------
    # Stage 1: text extraction
    # ------------------------------------------------------------------
    try:
        text = rag_service.extract_text(file_path, ext)
    except rag_service.DocumentExtractionError as exc:
        logger.warning(
            "Upload failed during text extraction (user_id=%s document_id=%s "
            "filename=%r type=%s): %s",
            user_id, document_id, original_filename, ext, exc,
        )
        _cleanup_failed_upload(document_id, file_path)
        return jsonify({"success": False, "message": str(exc)}), 400
    except Exception as exc:
        logger.exception(
            "Unexpected error during text extraction (user_id=%s document_id=%s "
            "filename=%r type=%s): %s: %s",
            user_id, document_id, original_filename, ext, type(exc).__name__, exc,
        )
        _cleanup_failed_upload(document_id, file_path)
        return jsonify(
            {
                "success": False,
                "message": "The file could not be read. Ensure it is not "
                "corrupted and try again.",
            }
        ), 500

    # ------------------------------------------------------------------
    # Stage 2: chunking, embedding and vector indexing
    # ------------------------------------------------------------------
    try:
        chunk_count = rag_service.index_document(document_id, user_id, text)
    except rag_service.EmbeddingGenerationError as exc:
        logger.exception(
            "Upload failed during embedding generation (user_id=%s document_id=%s "
            "filename=%r type=%s): %s",
            user_id, document_id, original_filename, ext, exc,
        )
        _cleanup_failed_upload(document_id, file_path, remove_embeddings=True)
        return jsonify({"success": False, "message": str(exc)}), 500
    except rag_service.EmbeddingServiceError as exc:
        logger.exception(
            "Upload failed during embedding initialization (user_id=%s document_id=%s "
            "filename=%r type=%s): %s",
            user_id, document_id, original_filename, ext, exc,
        )
        _cleanup_failed_upload(document_id, file_path, remove_embeddings=True)
        return jsonify({"success": False, "message": str(exc)}), 503
    except rag_service.VectorStoreError as exc:
        logger.exception(
            "Upload failed during vector indexing (user_id=%s document_id=%s "
            "filename=%r type=%s): %s",
            user_id, document_id, original_filename, ext, exc,
        )
        _cleanup_failed_upload(document_id, file_path, remove_embeddings=True)
        return jsonify({"success": False, "message": str(exc)}), 500
    except Exception as exc:
        logger.exception(
            "Unexpected indexing error (user_id=%s document_id=%s filename=%r "
            "type=%s): %s: %s",
            user_id, document_id, original_filename, ext, type(exc).__name__, exc,
        )
        _cleanup_failed_upload(document_id, file_path, remove_embeddings=True)
        return jsonify(
            {
                "success": False,
                "message": "File uploaded but processing failed while "
                "building the search index. Ensure the file is not corrupted "
                "and try again.",
            }
        ), 500

    if chunk_count == 0:
        # No usable text was extracted (e.g. an unreadable encoding).
        # Marking this as processed=True would silently create a document
        # that later fails every analyze/chat request with "No indexed
        # content was found".
        logger.warning(
            "Upload produced 0 chunks (user_id=%s document_id=%s filename=%r)",
            user_id, document_id, original_filename,
        )
        _cleanup_failed_upload(document_id, file_path, remove_embeddings=True)
        return jsonify(
            {
                "success": False,
                "message": "No readable text could be extracted from this file. "
                "Try a clearer scan/photo or a text-based PDF or DOCX.",
            }
        ), 400

    try:
        document.chunk_count = chunk_count
        document.processed = True
        db.session.commit()
    except Exception:
        db.session.rollback()
        logger.exception(
            "Failed to finalize uploaded document record (document_id=%s "
            "user_id=%s filename=%r)",
            document_id, user_id, original_filename,
        )
        _cleanup_failed_upload(document_id, file_path, remove_embeddings=True)
        return jsonify(
            {
                "success": False,
                "message": "The document was processed but its record could "
                "not be saved. Please try again.",
            }
        ), 500

    logger.info(
        "Document uploaded and indexed: %s (id=%s, chunks=%s)",
        original_filename, document_id, chunk_count,
    )
    return jsonify(
        {
            "success": True,
            "message": "Document uploaded and processed successfully.",
            "document": {
                "id": document_id,
                "filename": original_filename,
                "file_type": ext,
                "chunk_count": chunk_count,
            },
        }
    )


@chat_bp.route("/documents/<int:document_id>/delete", methods=["POST"])
@login_required
def delete_document(document_id):
    """Delete a document, its file on disk, and its vector embeddings."""
    document = Document.query.filter_by(
        id=document_id, user_id=current_user.id
    ).first()

    if document is None:
        return jsonify({"success": False, "message": "Document not found."}), 404

    file_path = os.path.join(current_app.config["UPLOAD_FOLDER"], document.filename)
    if os.path.exists(file_path):
        os.remove(file_path)

    try:
        rag_service.delete_document_embeddings(document.id)
    except Exception:
        logger.exception("Failed to delete embeddings for document_id=%s", document.id)

    # Purge any cached analysis results for this document so a future
    # document that happens to reuse this ID can never see stale cache.
    AnalysisCache.query.filter_by(document_id=document.id).delete()

    db.session.delete(document)
    db.session.commit()

    return jsonify({"success": True, "message": "Document deleted."})


@chat_bp.route("/chat/ask", methods=["POST"])
@login_required
def ask_question():
    """
    Handle an AJAX chat question: run the RAG pipeline and return the
    generated answer, saving the exchange to chat history.
    """
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    document_id = data.get("document_id")

    if not question:
        return jsonify({"success": False, "message": "Question cannot be empty."}), 400

    if document_id:
        owned = Document.query.filter_by(
            id=document_id, user_id=current_user.id
        ).first()
        if owned is None:
            return jsonify({"success": False, "message": "Invalid document."}), 403

    try:
        result = rag_service.answer_question(
            question=question, user_id=current_user.id, document_id=document_id
        ) or {}
    except Exception:
        logger.exception(
            "Chat question failed for user_id=%s document_id=%s",
            current_user.id, document_id,
        )
        return jsonify(
            {
                "success": False,
                "message": "Sorry, I could not answer that question right now. "
                "Please try again.",
            }
        ), 500

    answer = result.get("answer") or "Sorry, I could not generate an answer right now. Please try again."

    history_entry = ChatHistory(
        user_id=current_user.id,
        document_id=document_id,
        question=question,
        answer=answer,
    )
    db.session.add(history_entry)
    db.session.commit()

    return jsonify(
        {
            "success": True,
            "answer": answer,
            "sources": result.get("sources") or [],
            "timestamp": history_entry.timestamp.isoformat(),
        }
    )


@chat_bp.route("/chat/ask/stream", methods=["POST"])
@login_required
def ask_question_stream():
    """
    Stream a RAG chat answer as NDJSON events:
        {"event": "start"}
        {"event": "token", "data": "..."}
        {"event": "done", "answer": "...", "sources": [...], "timestamp": ...}
        {"event": "error", "message": "..."}

    Validation/auth errors are normal JSON HTTP errors (400/403). On a
    successful done event the exchange is saved to ChatHistory, matching
    the blocking /chat/ask route.
    """
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    document_id = data.get("document_id")

    if not question:
        return jsonify({"success": False, "message": "Question cannot be empty."}), 400

    if document_id:
        owned = Document.query.filter_by(
            id=document_id, user_id=current_user.id
        ).first()
        if owned is None:
            return jsonify({"success": False, "message": "Invalid document."}), 403

    user_id = current_user.id

    def generate():
        yield json.dumps({"event": "start"}, ensure_ascii=False) + "\n"
        try:
            for kind, payload in rag_service.stream_answer_question(
                question=question, user_id=user_id, document_id=document_id
            ):
                if kind == "token":
                    yield json.dumps(
                        {"event": "token", "data": payload},
                        ensure_ascii=False,
                    ) + "\n"
                elif kind == "done":
                    payload = payload or {}
                    answer = payload.get("answer") or ""
                    sources = payload.get("sources") or []
                    timestamp = None
                    if answer:
                        try:
                            history_entry = ChatHistory(
                                user_id=user_id,
                                document_id=document_id,
                                question=question,
                                answer=answer,
                            )
                            db.session.add(history_entry)
                            db.session.commit()
                            timestamp = history_entry.timestamp.isoformat()
                        except Exception:
                            db.session.rollback()
                            logger.exception(
                                "Failed to save chat history for user_id=%s "
                                "document_id=%s",
                                user_id, document_id,
                            )
                    yield json.dumps(
                        {
                            "event": "done",
                            "answer": answer,
                            "sources": sources,
                            "timestamp": timestamp,
                        },
                        ensure_ascii=False,
                    ) + "\n"
                elif kind == "error":
                    yield json.dumps(
                        {
                            "event": "error",
                            "message": str(
                                payload or "Something went wrong. Please try again."
                            ),
                        },
                        ensure_ascii=False,
                    ) + "\n"
                    return
        except Exception:
            db.session.rollback()
            logger.exception(
                "Chat stream failed unexpectedly for user_id=%s document_id=%s",
                user_id, document_id,
            )
            yield json.dumps(
                {
                    "event": "error",
                    "message": "Sorry, I could not answer that question right "
                    "now. Please try again.",
                },
                ensure_ascii=False,
            ) + "\n"

    response = Response(
        stream_with_context(generate()), mimetype="application/x-ndjson"
    )
    response.headers["Cache-Control"] = "no-cache"
    response.headers["X-Accel-Buffering"] = "no"
    return response


@chat_bp.route("/chat/history", methods=["GET"])
@login_required
def chat_history():
    """Return the current user's chat history as JSON (for reloading the chat window)."""
    document_id = request.args.get("document_id", type=int)

    query = ChatHistory.query.filter_by(user_id=current_user.id)
    if document_id:
        query = query.filter_by(document_id=document_id)

    history = query.order_by(ChatHistory.timestamp.asc()).all()

    return jsonify(
        {
            "success": True,
            "history": [
                {
                    "question": h.question,
                    "answer": h.answer,
                    "timestamp": h.timestamp.isoformat(),
                }
                for h in history
            ],
        }
    )


@chat_bp.route("/documents/<int:document_id>/analyze", methods=["POST"])
@login_required
def analyze_document(document_id):
    """
    Run structured document analysis on an uploaded document using the
    existing RAG pipeline and Ollama LLM.

    Accepts an optional JSON body:
        {"mode": "full" | "summary", "language": "<code>"}

    "mode" defaults to "full" (summary + dates + people + actions +
    clauses); "summary" returns only summary + dates.

    "language" defaults to "en". If set to a supported Indian language
    code (see rag_service.SUPPORTED_LANGUAGES), the analysis is generated
    in English first and then translated — the English generation logic
    is unaffected by this parameter.
    """
    document = Document.query.filter_by(
        id=document_id, user_id=current_user.id
    ).first()

    if document is None:
        return jsonify({"success": False, "message": "Document not found."}), 404

    if not document.processed:
        return jsonify(
            {
                "success": False,
                "message": "This document has not finished processing yet. "
                "Please wait a moment and try again.",
            }
        ), 400

    request_data = request.get_json(silent=True) or {}
    mode = request_data.get("mode", "full")
    language = request_data.get("language", "en")

    if mode not in ("full", "summary"):
        return jsonify(
            {
                "success": False,
                "message": "Invalid analysis mode. Use 'full' or 'summary'.",
            }
        ), 400

    if language not in rag_service.SUPPORTED_LANGUAGES:
        return jsonify(
            {
                "success": False,
                "message": "Unsupported language selected.",
            }
        ), 400

    # Check the cache first: an identical (document, mode, language)
    # request returns instantly instead of re-running the LLM pipeline.
    cached = AnalysisCache.query.filter_by(
        document_id=document.id, mode=mode, language=language
    ).first()

    if cached is not None:
        try:
            analysis = json.loads(cached.result_json)
        except (json.JSONDecodeError, ValueError):
            # Corrupted cache row (should not normally happen) — log it,
            # delete it, and fall through to regenerate fresh below.
            logger.exception(
                "Corrupted cache entry for document_id=%s mode=%s language=%s; regenerating",
                document_id, mode, language,
            )
            db.session.delete(cached)
            db.session.commit()
        else:
            # A full-mode cache row written before the risk-review upgrade
            # lacks risk_flags/suggested_questions/disclaimer — it never ran
            # the current prompt, so drop it and regenerate below instead of
            # serving a result that silently omits the new sections.
            if (
                mode == "full"
                and isinstance(analysis, dict)
                and "risk_flags" not in analysis
            ):
                logger.info(
                    "Pre-upgrade analysis cache for document_id=%s; regenerating with current prompt",
                    document_id,
                )
                db.session.delete(cached)
                db.session.commit()
            else:
                logger.info(
                    "Document analysis served from cache: document_id=%s mode=%s language=%s",
                    document_id, mode, language,
                )
                return jsonify({"success": True, "analysis": analysis, "cached": True})

    try:
        analysis = rag_service.analyze_document(
            document_id=document.id, user_id=current_user.id, mode=mode
        )
    except ValueError:
        return jsonify(
            {
                "success": False,
                "message": "No indexed content was found for this document.",
            }
        ), 400
    except rag_service.OllamaServiceError as exc:
        # Carries a specific, user-friendly reason (invalid key, rate limit,
        # model unavailable, network error) from the Ollama integration.
        logger.error("Ollama error during analysis for document_id=%s: %s", document_id, exc)
        return jsonify({"success": False, "message": str(exc)}), 502
    except Exception as exc:
        logger.exception("Document analysis failed for document_id=%s", document_id)
        return jsonify(
            {
                "success": False,
                "message": "Analysis failed (%s). Check the server log for details."
                % type(exc).__name__,
            }
        ), 500

    cacheable = True
    if language != "en":
        try:
            analysis = rag_service.translate_analysis(analysis, language)
            cacheable = not rag_service.translation_failed()
        except Exception:
            # translate_analysis() already fails safe internally, but this
            # guards against any unexpected error still reaching the route.
            cacheable = False
            logger.exception(
                "Unexpected error translating analysis for document_id=%s", document_id
            )

    # Store the freshly generated result in the cache for next time.
    # Uses the unique (document_id, mode, language) constraint to avoid
    # duplicate rows if two requests race each other.
    if not cacheable:
        return jsonify({"success": True, "analysis": analysis, "cached": False})

    try:
        cache_entry = AnalysisCache(
            document_id=document.id,
            mode=mode,
            language=language,
            result_json=json.dumps(analysis),
        )
        db.session.add(cache_entry)
        db.session.commit()
    except Exception:
        db.session.rollback()
        logger.exception(
            "Failed to write analysis cache for document_id=%s mode=%s language=%s",
            document_id, mode, language,
        )

    logger.info(
        "Document analyzed: document_id=%s mode=%s language=%s",
        document_id, mode, language,
    )
    return jsonify({"success": True, "analysis": analysis, "cached": False})


@chat_bp.route("/chat/clear", methods=["POST"])
@login_required
def clear_chat():
    """
    Delete the current user's chat history. If a document_id is given,
    only that document's chat history is cleared (matching whatever is
    currently displayed in the chat window); otherwise all of the
    user's chat history is cleared.

    Only ChatHistory rows are affected — documents, analysis cache,
    ChromaDB embeddings, and all other data are untouched.
    """
    data = request.get_json(silent=True) or {}
    document_id = data.get("document_id")

    query = ChatHistory.query.filter_by(user_id=current_user.id)
    if document_id:
        query = query.filter_by(document_id=document_id)

    deleted_count = query.delete()
    db.session.commit()

    logger.info(
        "Cleared %d chat message(s) for user_id=%s document_id=%s",
        deleted_count, current_user.id, document_id,
    )
    return jsonify({"success": True, "message": "Chat history cleared.", "deleted": deleted_count})
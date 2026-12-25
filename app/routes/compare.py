"""
app/routes/compare.py

Document version comparison blueprint: pick two of your own uploads,
get a deterministic grouped diff plus an optional AI significance
explanation, and download the comparison as a PDF report.
"""

import io
import logging
import xml.sax.saxutils as xml_escape

from flask import (
    Blueprint,
    render_template,
    request,
    jsonify,
    send_file,
)
from flask_login import login_required, current_user

from app.models import Document
from app.services import compare_service

compare_bp = Blueprint("compare", __name__)
logger = logging.getLogger(__name__)

# Cap on changes rendered into the downloadable PDF report.
REPORT_MAX_CHANGES = 100


def _resolve_documents():
    """
    Validate the requested pair (document_a, document_b) for the current
    user.

    Returns:
        tuple: (docs, error). Exactly one is not None: on success `docs`
        is the (doc_a, doc_b) pair and `error` is None; on failure `docs`
        is None and `error` is a (response, status) tuple to return.
    """
    data = request.get_json(silent=True) or {}

    try:
        id_a = int(data.get("document_a"))
        id_b = int(data.get("document_b"))
    except (TypeError, ValueError):
        return None, (
            jsonify(
                {"success": False, "message": "Please select two documents to compare."}
            ),
            400,
        )

    if id_a == id_b:
        return None, (
            jsonify(
                {"success": False, "message": "Please select two different documents."}
            ),
            400,
        )

    doc_a = Document.query.filter_by(id=id_a, user_id=current_user.id).first()
    doc_b = Document.query.filter_by(id=id_b, user_id=current_user.id).first()
    if doc_a is None or doc_b is None:
        return None, (
            jsonify(
                {"success": False, "message": "One or both documents were not found."}
            ),
            404,
        )

    for doc in (doc_a, doc_b):
        if not doc.processed:
            return None, (
                jsonify(
                    {
                        "success": False,
                        "message": f'"{doc.original_filename}" has not finished '
                        "processing yet. Please wait a moment and try again.",
                    }
                ),
                400,
            )

    return (doc_a, doc_b), None


def _text_or_error(doc, text):
    """400-response when a processed document has no extractable text."""
    if not text:
        return jsonify(
            {
                "success": False,
                "message": f'No text could be extracted from "{doc.original_filename}". '
                "It may be an image-only or scanned file without usable text.",
            }
        ), 400
    return None


def _explain_or_note(result, doc_a, doc_b):
    """Run the optional AI explanation; returns (explanation, ai_note)."""
    try:
        return (
            compare_service.explain_changes(
                result, doc_a.original_filename, doc_b.original_filename
            ),
            None,
        )
    except compare_service.OllamaServiceError as exc:
        # Deterministic diff still succeeds — explain later if desired.
        logger.warning("AI explanation unavailable for compare: %s", exc)
        return None, str(exc)
    except Exception:
        logger.exception("Unexpected error explaining comparison")
        return None, "AI explanation could not be generated."


@compare_bp.route("/compare")
@login_required
def compare_page():
    """Render the comparison page with the user's comparable documents."""
    docs = (
        Document.query.filter_by(user_id=current_user.id, processed=True)
        .order_by(Document.upload_date.desc())
        .all()
    )
    return render_template("compare.html", documents=docs)


@compare_bp.route("/compare", methods=["POST"])
@login_required
def run_comparison():
    """
    Compare two of the user's documents.

    Body (JSON): {document_a, document_b} — returns grouped changes,
    counts and similarity deterministically; the AI explanation is added
    when the local model is reachable (never required).
    """
    docs, error = _resolve_documents()
    if error is not None:
        return error
    doc_a, doc_b = docs

    text_a = compare_service.get_document_text(doc_a.id, current_user.id)
    text_b = compare_service.get_document_text(doc_b.id, current_user.id)

    err = _text_or_error(doc_a, text_a) or _text_or_error(doc_b, text_b)
    if err is not None:
        return err

    result = compare_service.compare_texts(text_a, text_b)

    explanation = None
    ai_note = None
    # The browser sends defer_explanation=true so the exact (deterministic)
    # differences are returned immediately; the slow local-LLM summary is
    # then fetched separately from /compare/explain. Without the flag the
    # original behaviour (summary included in this response) is unchanged.
    payload = request.get_json(silent=True) or {}
    if not payload.get("defer_explanation"):
        explanation, ai_note = _explain_or_note(result, doc_a, doc_b)

    logger.info(
        "Documents compared: user_id=%s doc_a=%s doc_b=%s changes=%s",
        current_user.id, doc_a.id, doc_b.id, result["total_changes"],
    )
    return jsonify(
        {
            "success": True,
            "result": {
                "document_a": {"id": doc_a.id, "filename": doc_a.original_filename},
                "document_b": {"id": doc_b.id, "filename": doc_b.original_filename},
                "similarity": result["similarity"],
                "total_changes": result["total_changes"],
                "counts": result["counts"],
                "changes": result["changes"],
                "truncated": result["truncated"],
                "explanation": explanation,
                "ai_note": ai_note,
            },
        }
    )


@compare_bp.route("/compare/explain", methods=["POST"])
@login_required
def explain_comparison():
    """
    Generate only the optional AI summary for a pair of the user's
    documents (the slow part), so /compare can return the exact diff at once.

    Body (JSON): {document_a, document_b} -> {success, explanation, ai_note}
    """
    docs, error = _resolve_documents()
    if error is not None:
        return error
    doc_a, doc_b = docs

    text_a = compare_service.get_document_text(doc_a.id, current_user.id)
    text_b = compare_service.get_document_text(doc_b.id, current_user.id)
    err = _text_or_error(doc_a, text_a) or _text_or_error(doc_b, text_b)
    if err is not None:
        return err

    result = compare_service.compare_texts(text_a, text_b)
    explanation, ai_note = _explain_or_note(result, doc_a, doc_b)
    return jsonify({"success": True, "explanation": explanation, "ai_note": ai_note})


def _report_story(result, explanation):
    """Build the ReportLab flowable list for the comparison report."""
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import Paragraph, Spacer, HRFlowable

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle", fontSize=15, leading=19, alignment=TA_CENTER,
            spaceAfter=16, fontName="Helvetica-Bold",
        )
    )
    styles.add(
        ParagraphStyle(
            name="Meta", fontSize=9.5, leading=13, alignment=TA_JUSTIFY,
            textColor=colors.HexColor("#4b5563"), spaceAfter=4, fontName="Helvetica",
        )
    )
    styles.add(
        ParagraphStyle(
            name="Head", fontSize=11.5, leading=14, spaceBefore=12, spaceAfter=6,
            fontName="Helvetica-Bold", textColor=colors.HexColor("#1f2937"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="ChangeLine", fontSize=9.5, leading=12.5, spaceAfter=3,
            fontName="Helvetica", textColor=colors.HexColor("#374151"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="SmallNote", fontSize=8, leading=10.5, alignment=TA_JUSTIFY,
            textColor=colors.grey, fontName="Helvetica-Oblique",
        )
    )

    esc = xml_escape.escape
    story = [Paragraph("Document Comparison Report", styles["ReportTitle"])]

    story.append(
        Paragraph(
            f"<b>Version A:</b> {esc(result['document_a']['filename'])}<br/>"
            f"<b>Version B:</b> {esc(result['document_b']['filename'])}<br/>"
            f"<b>Similarity:</b> {result['similarity']}% &nbsp;|&nbsp; "
            f"<b>Total changes:</b> {result['total_changes']} "
            f"(added {result['counts']['added']}, "
            f"removed {result['counts']['removed']}, "
            f"modified {result['counts']['modified']})",
            styles["Meta"],
        )
    )
    story.append(HRFlowable(width="100%", color=colors.lightgrey, thickness=0.75))

    if explanation:
        story.append(Paragraph("AI Summary", styles["Head"]))
        story.append(Paragraph(esc(explanation.get("overall", "")), styles["Meta"]))
        if explanation.get("significant_changes"):
            story.append(Paragraph("Significant Changes", styles["Head"]))
            for item in explanation["significant_changes"]:
                story.append(
                    Paragraph(
                        f"<b>{esc(item['change'])}</b> — {esc(item['significance'])}",
                        styles["ChangeLine"],
                    )
                )
        if explanation.get("recommendation"):
            story.append(Paragraph("What to Double-Check", styles["Head"]))
            story.append(Paragraph(esc(explanation["recommendation"]), styles["Meta"]))

    story.append(Paragraph("Detailed Changes", styles["Head"]))

    if not result["changes"]:
        story.append(
            Paragraph(
                "No differences were found between the extracted text of the two documents.",
                styles["ChangeLine"],
            )
        )

    for change in result["changes"][:REPORT_MAX_CHANGES]:
        kind = change["type"].upper()
        if change["type"] == "added":
            body = "<br/>".join(esc(l) for l in change["after"])
            story.append(
                Paragraph(f"<b>[{kind}]</b> {body}", styles["ChangeLine"])
            )
        elif change["type"] == "removed":
            body = "<br/>".join(esc(l) for l in change["before"])
            story.append(
                Paragraph(f"<b>[{kind}]</b> {body}", styles["ChangeLine"])
            )
        else:
            before = "<br/>".join(esc(l) for l in change["before"])
            after = "<br/>".join(esc(l) for l in change["after"])
            story.append(
                Paragraph(
                    f"<b>[{kind}]</b><br/>- {before}<br/>+ {after}",
                    styles["ChangeLine"],
                )
            )

    remaining = max(0, len(result.get("changes", [])) - REPORT_MAX_CHANGES)
    if remaining:
        story.append(
            Paragraph(f"({remaining} further changes omitted from this report.)",
                      styles["SmallNote"])
        )

    story.append(Spacer(1, 18))
    story.append(
        Paragraph(
            "Generated by LegalGPT. This report is AI-assisted informational "
            "output for comparing two documents, not legal advice. Differences "
            "shown are based on the extracted text of the files.",
            styles["SmallNote"],
        )
    )
    return story


@compare_bp.route("/compare/report", methods=["POST"])
@login_required
def comparison_report():
    """
    Download the comparison of two documents as a PDF report.

    Body (JSON): {document_a, document_b, explanation?} — the deterministic
    diff is recomputed server-side; any AI explanation already computed by
    the client's comparison request is embedded if provided.
    """
    docs, error = _resolve_documents()
    if error is not None:
        return error
    doc_a, doc_b = docs

    text_a = compare_service.get_document_text(doc_a.id, current_user.id)
    text_b = compare_service.get_document_text(doc_b.id, current_user.id)

    err = _text_or_error(doc_a, text_a) or _text_or_error(doc_b, text_b)
    if err is not None:
        return err

    result = compare_service.compare_texts(text_a, text_b)
    result["document_a"] = {"id": doc_a.id, "filename": doc_a.original_filename}
    result["document_b"] = {"id": doc_b.id, "filename": doc_b.original_filename}

    data = request.get_json(silent=True) or {}
    explanation = data.get("explanation")
    if not isinstance(explanation, dict):
        explanation = None

    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        topMargin=0.9 * 72,
        bottomMargin=0.9 * 72,
        leftMargin=0.9 * 72,
        rightMargin=0.9 * 72,
    )
    doc.build(_report_story(result, explanation))
    buffer.seek(0)

    safe_a = "".join(c if c.isalnum() else "_" for c in
                     doc_a.original_filename)[:40].strip("_")
    safe_b = "".join(c if c.isalnum() else "_" for c in
                     doc_b.original_filename)[:40].strip("_")

    logger.info(
        "Comparison report generated: user_id=%s doc_a=%s doc_b=%s",
        current_user.id, doc_a.id, doc_b.id,
    )
    return send_file(
        buffer,
        as_attachment=True,
        download_name=f"comparison_{safe_a}_vs_{safe_b}.pdf",
        mimetype="application/pdf",
    )

/**
 * compare.js
 * Runs a comparison of two selected documents, renders grouped changes
 * (added / removed / modified) with stats and the optional AI summary,
 * and downloads the PDF report.
 */

let lastComparison = null;

document.addEventListener("DOMContentLoaded", () => {
    const compareBtn = document.getElementById("compareBtn");
    if (!compareBtn) return; // fewer than two documents — page shows notice

    compareBtn.addEventListener("click", runCompare);
    document.getElementById("reportBtn").addEventListener("click", downloadReport);
});

function $(id) {
    return document.getElementById(id);
}

function showFormError(message) {
    const box = $("compareFormError");
    box.textContent = message || "";
    box.classList.toggle("d-none", !message);
}

/** Switches the panel between loading / error / empty / result. */
function setPanelState(state) {
    ["compareLoading", "compareError", "compareEmpty", "compareResult"].forEach((id) =>
        $(id).classList.add("d-none")
    );
    $(state === "result" ? "compareResult" : `compare${state.charAt(0).toUpperCase()}${state.slice(1)}`)
        .classList.remove("d-none");
}

function runCompare() {
    const documentA = parseInt($("docA").value, 10);
    const documentB = parseInt($("docB").value, 10);

    showFormError("");
    if (!documentA || !documentB || documentA === documentB) {
        showFormError("Please select two different documents.");
        return;
    }

    const btn = $("compareBtn");
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner-border spinner-border-sm me-1"></span> Comparing...';
    $("reportBtn").classList.add("d-none");
    setPanelState("loading");

    fetch("/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ document_a: documentA, document_b: documentB, defer_explanation: true }),
    })
        .then((res) => res.json().then((data) => ({ ok: res.ok, data })))
        .then(({ ok, data }) => {
            if (ok && data.success) {
                lastComparison = data.result;
                renderComparison(data.result);
                setPanelState("result");
                $("reportBtn").classList.remove("d-none");
                if (!data.result.explanation && !data.result.ai_note) {
                    loadExplanation(data.result);
                }
            } else {
                setPanelState("error");
                $("compareErrorMessage").textContent =
                    data.message || "Comparison failed. Please try again.";
            }
        })
        .catch(() => {
            setPanelState("error");
            $("compareErrorMessage").textContent = "Failed to reach the server.";
        })
        .finally(() => {
            btn.disabled = false;
            btn.innerHTML = '<i class="bi bi-files me-1"></i> Compare Documents';
        });
}

function downloadReport() {
    if (!lastComparison) return;

    const btn = $("reportBtn");
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner-border spinner-border-sm me-1"></span> Building...';

    fetch("/compare/report", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            document_a: lastComparison.document_a.id,
            document_b: lastComparison.document_b.id,
            explanation: lastComparison.explanation,
        }),
    })
        .then((res) => {
            if (!res.ok) throw new Error("report failed");
            return res.blob();
        })
        .then((blob) => {
            const url = URL.createObjectURL(blob);
            const link = document.createElement("a");
            link.href = url;
            link.download = `comparison_${sanitize(lastComparison.document_a.filename)}_vs_${sanitize(
                lastComparison.document_b.filename
            )}.pdf`;
            document.body.appendChild(link);
            link.click();
            link.remove();
            URL.revokeObjectURL(url);
        })
        .catch(() => {
            showFormError("The PDF report could not be downloaded. Please try again.");
        })
        .finally(() => {
            btn.disabled = false;
            btn.innerHTML = '<i class="bi bi-file-earmark-pdf me-1"></i> Download PDF Report';
        });
}

function sanitize(name) {
    return String(name || "doc").replace(/[^a-z0-9]+/gi, "_").slice(0, 40);
}

/** HTML for the AI summary card, its unavailable note, or the pending state. */
function aiSectionHtml(result) {
    if (result.explanation) {
        const exp = result.explanation;
        const sigItems = (exp.significant_changes || [])
            .map(
                (item) => `
                <div class="cmp-sig-item">
                    <div class="cmp-sig-change">${escapeHtml(item.change)}</div>
                    <div class="cmp-sig-text">${escapeHtml(item.significance)}</div>
                </div>`
            )
            .join("");
        return `
            <div class="cmp-card cmp-ai-card">
                <div class="cmp-card-title"><i class="bi bi-stars"></i> What Changed (AI Summary)</div>
                <div class="cmp-card-body">
                    <p class="cmp-overall">${escapeHtml(exp.overall || "")}</p>
                    ${sigItems}
                    ${exp.recommendation ? `<div class="cmp-recommendation"><i class="bi bi-check2-circle"></i> ${escapeHtml(exp.recommendation)}</div>` : ""}
                </div>
            </div>`;
    }
    if (result.ai_note) {
        return `
            <div class="cmp-note">
                <i class="bi bi-info-circle"></i>
                <span>The AI summary is unavailable right now (${escapeHtml(result.ai_note)}).
                The exact text differences below were computed without the AI.</span>
            </div>`;
    }
    return `
        <div class="cmp-note">
            <span class="spinner-border spinner-border-sm me-2"></span>
            <span>The exact differences below are ready. The AI summary is still being
            written and will appear here (a local model can take a minute or two).</span>
        </div>`;
}

let explainToken = 0;

/** Fetches the AI summary separately and fills the #aiSlot placeholder. */
function loadExplanation(result) {
    const token = ++explainToken;
    fetch("/compare/explain", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            document_a: result.document_a.id,
            document_b: result.document_b.id,
        }),
    })
        .then((res) => res.json().then((data) => ({ ok: res.ok, data })))
        .then(({ ok, data }) => {
            if (token !== explainToken || lastComparison !== result) return; // stale
            const update = ok && data.success
                ? { explanation: data.explanation, ai_note: data.ai_note }
                : { explanation: null, ai_note: data.message || "AI summary failed." };
            result.explanation = update.explanation;
            result.ai_note = update.ai_note || (update.explanation ? null : "no summary returned");
            const slot = $("aiSlot");
            if (slot) slot.innerHTML = aiSectionHtml(result);
        })
        .catch(() => {
            if (token !== explainToken || lastComparison !== result) return;
            result.ai_note = "could not reach the server";
            const slot = $("aiSlot");
            if (slot) slot.innerHTML = aiSectionHtml(result);
        });
}

/** Renders stats, AI summary and grouped changes into #compareResult. */
function renderComparison(result) {
    const container = $("compareResult");
    const parts = [];

    parts.push(`
        <div class="cmp-stats">
            <div class="cmp-stat">
                <div class="cmp-stat-value">${result.similarity}%</div>
                <div class="cmp-stat-label">Similarity</div>
            </div>
            <div class="cmp-stat cmp-stat-added">
                <div class="cmp-stat-value">${result.counts.added}</div>
                <div class="cmp-stat-label">Added</div>
            </div>
            <div class="cmp-stat cmp-stat-removed">
                <div class="cmp-stat-value">${result.counts.removed}</div>
                <div class="cmp-stat-label">Removed</div>
            </div>
            <div class="cmp-stat cmp-stat-modified">
                <div class="cmp-stat-value">${result.counts.modified}</div>
                <div class="cmp-stat-label">Modified</div>
            </div>
        </div>`);

    parts.push(`<div id="aiSlot">${aiSectionHtml(result)}</div>`);

    parts.push(`
        <div class="cmp-card">
            <div class="cmp-card-title">
                <i class="bi bi-list-ul"></i> Detailed Changes
                ${result.total_changes ? `<span class="cmp-count-badge">${result.total_changes} total</span>` : ""}
            </div>
            <div class="cmp-card-body">`);

    if (!result.changes || result.changes.length === 0) {
        parts.push(
            `<p class="mb-0 text-muted">No differences were found between the extracted text of these two documents.</p>`
        );
    } else {
        result.changes.forEach((change) => {
            parts.push(renderChange(change));
        });
        if (result.truncated) {
            parts.push(
                `<p class="cmp-truncated mb-0"><i class="bi bi-exclamation-circle"></i>
                 Only the first ${result.changes.length} changes are listed; ${result.total_changes - result.changes.length} more were counted.</p>`
            );
        }
    }

    parts.push("</div></div>");

    parts.push(`
        <div class="cmp-disclaimer">
            <i class="bi bi-info-circle-fill"></i>
            <span>Based on the extracted text of both files. This comparison is informational
            only and is not legal advice.</span>
        </div>`);

    container.innerHTML = parts.join("");
}

function renderChange(change) {
    if (change.type === "added") {
        return `
            <div class="cmp-change cmp-change-added">
                <span class="cmp-change-badge">+ Added</span>
                ${change.after.map((l) => `<div class="cmp-line">${escapeHtml(l)}</div>`).join("")}
            </div>`;
    }
    if (change.type === "removed") {
        return `
            <div class="cmp-change cmp-change-removed">
                <span class="cmp-change-badge">− Removed</span>
                ${change.before.map((l) => `<div class="cmp-line">${escapeHtml(l)}</div>`).join("")}
            </div>`;
    }
    return `
        <div class="cmp-change cmp-change-modified">
            <span class="cmp-change-badge">~ Modified</span>
            ${change.before.map((l) => `<div class="cmp-line cmp-line-before">− ${escapeHtml(l)}</div>`).join("")}
            ${change.after.map((l) => `<div class="cmp-line cmp-line-after">+ ${escapeHtml(l)}</div>`).join("")}
        </div>`;
}

/** Escapes text originating from documents/LLM before HTML insertion. */
function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
}

/**
 * generate.js
 * Advanced document generator: switches document-type field sets,
 * validates the guided form, fetches an optional editable AI draft
 * (with regenerate), submits fields + format + edited draft content,
 * and renders the result with PDF/DOCX download + email actions.
 */

let lastGeneratedDocId = null;

document.addEventListener("DOMContentLoaded", () => {
    initTypeSwitcher();
    initFormSubmit();
    initDraftButtons();
    initEmailModal();
});

/** The currently selected export format: "pdf" or "docx". */
function selectedFormat() {
    const checked = document.querySelector('input[name="exportFormat"]:checked');
    return checked ? checked.value : "pdf";
}

/**
 * Shows only the field set matching the currently selected document type.
 */
function initTypeSwitcher() {
    const typeSelect = document.getElementById("documentType");

    const showFieldsFor = (type) => {
        document.querySelectorAll(".doc-fields").forEach((el) => {
            el.classList.toggle("d-none", el.dataset.type !== type);
        });
        clearFormError();
    };

    typeSelect.addEventListener("change", () => showFieldsFor(typeSelect.value));
    showFieldsFor(typeSelect.value);
}

function ensureFormErrorBox() {
    let box = document.getElementById("formError");
    if (box) return box;
    const form = document.getElementById("generateForm");
    if (!form) return null;
    box = document.createElement("div");
    box.id = "formError";
    box.className = "alert alert-danger d-none py-2";
    box.setAttribute("role", "alert");
    form.appendChild(box);
    return box;
}

function showFormError(message) {
    const box = ensureFormErrorBox();
    if (!box) return;
    box.textContent = message;
    box.classList.remove("d-none");
}

function clearFormError() {
    const box = document.getElementById("formError");
    if (box) box.classList.add("d-none");
}

/** The field set of the currently selected document type. */
function visibleFieldSet() {
    const type = document.getElementById("documentType").value;
    return document.querySelector(`.doc-fields[data-type="${type}"]`);
}

/** Reads all inputs/textareas of the visible field set into an object. */
function collectFields() {
    const values = {};
    visibleFieldSet().querySelectorAll("input, textarea").forEach((field) => {
        if (field.name) values[field.name] = field.value;
    });
    return values;
}

/**
 * Client-side validation for fields marked data-required in the visible
 * set. Returns a list of missing field labels (empty when valid).
 */
function missingRequiredLabels() {
    const missing = [];
    visibleFieldSet().querySelectorAll("[data-required]").forEach((field) => {
        if (!field.value.trim()) {
            const wrap = field.closest(".mb-2, .mb-3");
            const label = wrap ? wrap.querySelector("label") : null;
            missing.push(label ? label.textContent.trim() : field.name);
        }
    });
    return missing;
}

function validateForm() {
    const missing = missingRequiredLabels();
    if (missing.length) {
        showFormError(`Please fill in: ${missing.join(", ")}.`);
        const firstEmpty = visibleFieldSet().querySelector("[data-required]");
        if (firstEmpty) firstEmpty.focus();
        return false;
    }
    clearFormError();
    return true;
}

/**
 * Submits the visible field set (+ format + any edited draft content)
 * to /generate/<type> and renders the result.
 */
let generationInFlight = false;

function initFormSubmit() {
    const form = document.getElementById("generateForm");
    const generateBtn = document.getElementById("generateBtn");

    form.addEventListener("submit", (e) => {
        e.preventDefault();

        if (generationInFlight) return;
        if (!validateForm()) return;

        const type = document.getElementById("documentType").value;
        const values = collectFields();
        const formData = new FormData();
        Object.entries(values).forEach(([key, value]) => formData.append(key, value));

        formData.append("format", selectedFormat());

        // If the AI draft editor is in use, export exactly that text.
        const draftEditor = document.getElementById("draftEditor");
        const draftText = document.getElementById("draftText");
        if (!draftEditor.classList.contains("d-none") && draftText.value.trim()) {
            formData.append("content", draftText.value.trim());
        }

        const resultDiv = document.getElementById("generateResult");
        resultDiv.innerHTML = `
            <div class="text-muted py-5">
                <div class="spinner-border spinner-border-sm me-2"></div> Generating document...
            </div>`;

        generationInFlight = true;
        const originalBtnHtml = generateBtn.innerHTML;
        generateBtn.disabled = true;
        generateBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-1"></span> Generating...';
        const restoreButton = () => {
            generationInFlight = false;
            generateBtn.disabled = false;
            generateBtn.innerHTML = originalBtnHtml;
        };

        fetch(`/generate/${type}`, { method: "POST", body: formData })
            .then(async (res) => {
                let data = null;
                try {
                    data = await res.json();
                } catch (parseErr) {
                    throw new Error(`Unexpected server response (HTTP ${res.status}).`);
                }
                if (data.success) {
                    renderGeneratedResult(data.document);
                } else {
                    resultDiv.innerHTML = `<div class="text-danger py-4"></div>`;
                    resultDiv.firstElementChild.textContent =
                        data.message || "Could not generate the document. Please try again.";
                }
            })
            .catch((err) => {
                resultDiv.innerHTML = `<div class="text-danger py-4"></div>`;
                resultDiv.firstElementChild.textContent =
                    err && err.message && !err.message.includes("Failed to fetch")
                        ? err.message
                        : "Failed to reach the server. Please check your connection and try again.";
            })
            .finally(restoreButton);
    });
}

// ==========================================================================
// AI drafting (fetch → editable textarea → regenerate)
// ==========================================================================

function initDraftButtons() {
    document.getElementById("draftBtn").addEventListener("click", () => requestDraft());
    document.getElementById("regenerateBtn").addEventListener("click", () => requestDraft());
}

/**
 * Requests an AI draft for the visible field values, then shows it in
 * the editable review textarea. Reused by the Draft and Regenerate
 * buttons — regenerating replaces whatever is in the editor.
 *
 * Primary path is the streaming endpoint (/generate/<type>/draft/stream):
 * draft tokens arrive as they are generated (a full draft can take two or
 * more minutes on a CPU-only box), with live elapsed/progress feedback on
 * the button. Falls back to the original blocking endpoint if the stream
 * cannot be established.
 */
function requestDraft() {
    if (!validateForm()) return;

    const type = document.getElementById("documentType").value;
    const fields = collectFields();
    const longDraftBox = document.getElementById("longDraft");
    const extended = !!(longDraftBox && longDraftBox.checked);
    const btn = document.getElementById("draftBtn");
    const regenBtn = document.getElementById("regenerateBtn");

    btn.disabled = true;
    regenBtn.disabled = true;

    const startedAt = Date.now();
    let charsReceived = 0;
    let draftTimer = null;

    const setButtonBusy = () => {
        const secs = Math.round((Date.now() - startedAt) / 1000);
        btn.innerHTML =
            '<span class="spinner-border spinner-border-sm me-1"></span> Drafting... ' +
            `${secs}s` + (charsReceived ? ` · ${charsReceived.toLocaleString()} chars` : "");
    };
    setButtonBusy();
    draftTimer = setInterval(setButtonBusy, 1000);

    const openDraftEditor = (draft) => {
        const draftText = document.getElementById("draftText");
        draftText.value = draft;
        document.getElementById("draftEditor").classList.remove("d-none");
        draftText.focus();
    };

    const finish = () => {
        clearInterval(draftTimer);
        btn.disabled = false;
        regenBtn.disabled = false;
        btn.innerHTML = '<i class="bi bi-stars"></i> Draft with AI';
    };

    streamDraft(type, fields, { openDraftEditor, setChars: (n) => { charsReceived = n; setButtonBusy(); } }, extended)
        .catch(() => blockingDraft(type, fields, { openDraftEditor }, extended))
        .finally(finish);
}

/**
 * Consumes the NDJSON stream from /generate/<type>/draft/stream.
 *
 * Resolves when the draft is complete or a structured error was shown;
 * rejects only when the stream itself cannot be established (caller then
 * falls back to the blocking route).
 */
async function streamDraft(type, fields, ui, extended = false) {
    const res = await fetch(`/generate/${type}/draft/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...fields, extended }),
    });

    if (!res.ok || !res.body || typeof res.body.getReader !== "function") {
        let message = null;
        try { message = (await res.json()).message; } catch (e) { /* HTML body */ }
        if (message) {
            showFormError(message);
            return { handled: true };
        }
        throw new Error("stream unavailable");
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let charsProgress = 0;

    while (true) {
        let chunk;
        try {
            chunk = await reader.read();
        } catch (readErr) {
            if (charsProgress > 0) {
                showFormError("The connection was interrupted while drafting. Please try again.");
                return;
            }
            throw readErr;
        }
        if (chunk.done) break;

        buffer += decoder.decode(chunk.value, { stream: true });
        let nl;
        while ((nl = buffer.indexOf("\n")) >= 0) {
            const line = buffer.slice(0, nl).trim();
            buffer = buffer.slice(nl + 1);
            if (!line) continue;
            let evt;
            try { evt = JSON.parse(line); } catch (e) { continue; }

            if (evt.event === "token") {
                charsProgress += (evt.data || "").length;
                ui.setChars(charsProgress);
            } else if (evt.event === "done") {
                ui.openDraftEditor(evt.draft);
                return;
            } else if (evt.event === "error") {
                showFormError(evt.message || "Could not create a draft. Please try again.");
                return;
            }
        }
    }

    if (charsProgress > 0) {
        showFormError("The server closed the connection before the draft completed. Please try again.");
        return;
    }
    throw new Error("empty stream");
}

/** Original blocking draft call, kept as fallback. */
async function blockingDraft(type, fields, ui, extended = false) {
    try {
        const res = await fetch(`/generate/${type}/draft`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ ...fields, extended }),
        });
        const data = await res.json();
        if (res.ok && data.success) {
            ui.openDraftEditor(data.draft);
        } else {
            showFormError(data.message || "Could not create a draft. Please try again.");
        }
    } catch (e) {
        showFormError("Failed to reach the server while drafting. Please try again.");
    }
}

/**
 * Renders the generated-document result card with download/email actions.
 * @param {{id: number, title: string, format?: string, download_url: string}} doc
 */
function renderGeneratedResult(doc) {
    lastGeneratedDocId = doc.id;
    const format = (doc.format || "pdf").toLowerCase();
    const isDocx = format === "docx";
    const resultDiv = document.getElementById("generateResult");

    resultDiv.innerHTML = `
        <div class="text-start">
            <div class="d-flex align-items-center mb-3">
                <div class="stat-icon icon-green me-2" style="width:42px;height:42px;">
                    <i class="bi bi-check-circle"></i>
                </div>
                <div>
                    <div class="fw-semibold"></div>
                    <div class="text-muted small">Generated as ${isDocx ? "DOCX" : "PDF"}</div>
                </div>
            </div>
            <a href="${doc.download_url}" class="btn btn-success w-100 mb-2">
                <i class="bi bi-download"></i> Download ${isDocx ? "DOCX" : "PDF"}
            </a>
            <button class="btn btn-outline-primary w-100" data-bs-toggle="modal" data-bs-target="#emailModal">
                <i class="bi bi-envelope"></i> Email this Document
            </button>
        </div>
    `;
    // Title set via textContent so stored titles render verbatim.
    resultDiv.querySelector(".fw-semibold").textContent = doc.title;
}

/**
 * Wires up the "Send" button inside the email modal.
 */
function initEmailModal() {
    document.getElementById("sendEmailBtn").addEventListener("click", () => {
        const email = document.getElementById("emailRecipient").value.trim();
        const statusDiv = document.getElementById("emailStatus");

        if (!email) {
            statusDiv.innerHTML = `<div class="text-danger small">Please enter a recipient email.</div>`;
            return;
        }
        if (!lastGeneratedDocId) {
            statusDiv.innerHTML = `<div class="text-danger small">Generate a document first.</div>`;
            return;
        }

        statusDiv.innerHTML = `<div class="text-muted small"><div class="spinner-border spinner-border-sm me-2"></div>Sending...</div>`;

        fetch(`/generated/${lastGeneratedDocId}/email`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ email }),
        })
            .then((res) => res.json())
            .then((data) => {
                statusDiv.innerHTML = data.success
                    ? `<div class="text-success small"><i class="bi bi-check-circle"></i> ${data.message}</div>`
                    : `<div class="text-danger small"><i class="bi bi-x-circle"></i> ${data.message}</div>`;
            })
            .catch(() => {
                statusDiv.innerHTML = `<div class="text-danger small">Failed to send email.</div>`;
            });
    });
}

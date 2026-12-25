/**
 * problem.js
 * Drives the Legal Problem Solver page: validates the guided form,
 * calls /problem-solver/solve, and renders the structured plan
 * (overview, needs-more-info questions, laws, steps, checklist,
 * evidence, escalation, verified official links, disclaimer).
 * Also reopens saved plans from the Recent Plans list.
 */

document.addEventListener("DOMContentLoaded", () => {
    initProblemForm();
    initHistory();
    initRetry();
    initCategoryHint();
    initCharCount();
});

function $(id) {
    // Null-safe: a missing element returns a harmless stub instead of crashing.
    return document.getElementById(id) || {
        classList: { add() {}, remove() {} },
        style: {}, dataset: {}, value: "", textContent: "", innerHTML: "",
        addEventListener() {}, focus() {}, requestSubmit() {},
    };
}

/** Switches the result panel between loading / error / empty / result. */
function setPanelState(state) {
    ["problemLoading", "problemError", "problemEmpty", "problemResult"].forEach((id) => {
        $(id).classList.add("d-none");
    });
    if (state === "loading") $("problemLoading").classList.remove("d-none");
    if (state === "error") $("problemError").classList.remove("d-none");
    if (state === "empty") $("problemEmpty").classList.remove("d-none");
    if (state === "result") $("problemResult").classList.remove("d-none");
}

// Success/error handlers set fresh on every submission (closures over that
// submission's state); used by both the streaming and blocking paths.
let showSuccess = null;
let showError = null;

/** Shows (or hides) the inline form-level validation error. */
function showFormError(message) {
    const box = $("problemFormError");
    if (!message) {
        box.classList.add("d-none");
        box.textContent = "";
        return;
    }
    box.textContent = message;
    box.classList.remove("d-none");
}

/** Live status line inside the loading panel ("x s", chars received...). */
let loadingTimer = null;
let loadingChars = 0;

function startLoadingStatus() {
    const el = $("problemLoadingStatus");
    const startedAt = Date.now();
    loadingChars = 0;
    const render = () => {
        const secs = Math.round((Date.now() - startedAt) / 1000);
        el.textContent = `${secs}s elapsed` +
            (loadingChars ? ` · ${loadingChars.toLocaleString()} chars received` : "");
    };
    render();
    if (loadingTimer) clearInterval(loadingTimer);
    loadingTimer = setInterval(render, 1000);
}

function stopLoadingStatus() {
    if (loadingTimer) { clearInterval(loadingTimer); loadingTimer = null; }
}

/** Keeps the category description hint under the select in sync. */
function initCategoryHint() {
    const select = $("problemCategory");
    const hint = $("categoryHint");
    const update = () => {
        const option = select.options[select.selectedIndex];
        // "Label — description" is rendered as "Label: description" in options;
        // the hint below the select carries the full description from data.
        hint.textContent = option.dataset.description || option.textContent;
    };
    select.addEventListener("change", update);
    update();
}

/** Shows a live character count under the description box. */
function initCharCount() {
    const area = $("problemDescription");
    const counter = $("charCount");
    area.addEventListener("input", () => {
        counter.textContent = `${area.value.length} chars`;
    });
}

function initRetry() {
    $("retrySolveBtn").addEventListener("click", () => $("problemForm").requestSubmit());
}

function initProblemForm() {
    $("problemForm").addEventListener("submit", (e) => {
        e.preventDefault();
        submitProblem();
    });
}

/**
 * Reads the form, validates client-side, and requests the plan.
 *
 * Primary path is the streaming endpoint (/problem-solver/solve/stream):
 * progress tokens are counted live so the user can see the local model
 * working, and the final "done" event carries the same persisted plan the
 * blocking route returns. If streaming is unavailable (old browser, no
 * ReadableStream) or the stream itself fails before any event arrives,
 * it falls back to the original blocking JSON route.
 */
function submitProblem() {
    const category = $("problemCategory").value;
    const description = $("problemDescription").value.trim();
    const state = $("problemState").value.trim();
    const keyDates = $("problemDates").value.trim();
    const goal = $("problemGoal").value.trim();

    const minChars = parseInt(
        document.getElementById("problemForm").dataset.minChars || "40",
        10
    );

    if (description.length < minChars) {
        showFormError(`Please describe your situation in at least ${minChars} characters.`);
        $("problemDescription").focus();
        return;
    }
    showFormError("");

    const btn = $("solveBtn");
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner-border spinner-border-sm me-1"></span> Generating...';
    setPanelState("loading");
    startLoadingStatus();

    const payload = { category, description, state, key_dates: keyDates, goal };
    const finish = () => {
        stopLoadingStatus();
        btn.disabled = false;
        btn.innerHTML = '<i class="bi bi-signpost-split me-1"></i> Get Next Steps';
    };

    showSuccess = (data) => {
        try {
            renderPlan(data.result || {});
            setPanelState("result");
        } catch (err) {
            console.error("renderPlan failed", err);
            showError("The plan was generated but could not be displayed. Please try again.");
            return;
        }
        try { addHistoryEntry(data.solve_id, data.result || {}, data.created_at); }
        catch (err) { console.error("addHistoryEntry failed", err); }
    };
    showError = (message) => {
        setPanelState("error");
        $("problemErrorMessage").textContent =
            message || "Could not generate a plan. Please try again.";
    };

    // Stream first; on ANY transport/parse problem fall back to the blocking
    // route; whatever happens, never leave the panel stuck on "loading".
    let settled = false;
    const origSuccess = showSuccess;
    const origError = showError;
    showSuccess = (d) => { settled = true; origSuccess(d); };
    showError = (m) => { settled = true; origError(m); };

    streamSolve(payload)
        .catch((err) => {
            console.warn("Streaming failed, falling back:", err);
            if (settled) return;
            return blockingSolve(payload);
        })
        .catch((err) => {
            console.error("Problem solver failed", err);
            if (!settled) showError("Something went wrong while generating your plan. Please try again.");
        })
        .then(() => {
            if (!settled) showError("No response was received from the server. Please try again.");
            finish();
        });
}

/**
 * Consumes the NDJSON stream from /problem-solver/solve/stream.
 *
 * Resolves with nothing on success ("done" was handled) and rejects
 * immediately when the server reports a terminal error, when the response
 * is not a stream, or when streaming is unsupported — the caller falls
 * back to the blocking route in those cases.
 */
async function streamSolve(payload) {
    const res = await fetch("/problem-solver/solve/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        credentials: "same-origin",
    });

    if (!res.ok || !res.body || typeof res.body.getReader !== "function") {
        // Structured error we can show directly (validation, CSRF, 502...).
        let message = null;
        try { message = (await res.json()).message; } catch (e) { /* HTML body */ }
        if (message) {
            showError(message);
            stopLoadingStatus();
            return { handled: true };
        }
        throw new Error("stream unavailable");
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    const handleEvent = (evt) => {
        switch (evt.event) {
            case "token":
                loadingChars += (evt.data || "").length;
                return null;
            case "done":
                showSuccess(evt);
                return true;
            case "error":
                showError(evt.message);
                return true;
            default:
                return null;
        }
    };

    while (true) {
        let chunk;
        try {
            chunk = await reader.read();
        } catch (readErr) {
            if (loadingChars > 0) {
                // We had live progress; losing the connection mid-stream is
                // a genuine transport failure — tell the user precisely.
                showError("The connection was interrupted while generating your plan. Please try again.");
                stopLoadingStatus();
                return;
            }
            throw readErr; // nothing received yet -> caller falls back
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
            const finished = handleEvent(evt);
            if (finished) {
                stopLoadingStatus();
                return;
            }
        }
    }

    // Stream ended without a terminal event — treat as a failure we cannot
    // interpret; fall back only if nothing was ever streamed.
    if (loadingChars > 0) {
        showError("The server closed the connection before the plan completed. Please try again.");
        stopLoadingStatus();
        return;
    }
    throw new Error("empty stream");
}

/** Original blocking JSON call, kept as fallback (and used by tests). */
async function blockingSolve(payload) {
    try {
        const res = await fetch("/problem-solver/solve", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        let data = {};
        try { data = await res.json(); } catch (e) { /* non-JSON (HTML error page) */ }
        if (res.ok && data.success) {
            showSuccess(data);
        } else {
            showError(data.message ||
                `The server returned an error (HTTP ${res.status}). Please refresh the page and try again.`);
        }
    } catch (e) {
        showError("Failed to reach the server. Please check your connection and try again.");
    }
}

/** Prepends the freshly generated plan to the Recent Plans list. */
function addHistoryEntry(solveId, result, createdAt) {
    const list = document.getElementById("historyList");
    if (!list || !solveId) return;

    const placeholder = list.querySelector("p.text-muted");
    if (placeholder) placeholder.remove();

    const date = createdAt ? new Date(createdAt) : new Date();
    const button = document.createElement("button");
    button.type = "button";
    button.className = "history-item";
    button.dataset.solveId = String(solveId);
    button.innerHTML = `
        <span class="history-cat">${escapeHtml(result.category_label || "Plan")}</span>
        <span class="history-desc">${escapeHtml(($("problemDescription").value || "").slice(0, 90))}</span>
        <span class="history-date">${date.toLocaleString("en-IN", {
            day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit",
        })}</span>
    `;
    list.prepend(button);
    // Cap the list at 10 entries like the server-rendered one.
    while (list.children.length > 10) list.lastElementChild.remove();
}

/** Wires the Recent Plans list (delegated, so prepended items work too). */
function initHistory() {
    document.addEventListener("click", (e) => {
        const item = e.target.closest(".history-item");
        if (!item) return;
        const solveId = item.dataset.solveId;
        if (!solveId) return;

        setPanelState("loading");
        fetch(`/problem-solver/history/${solveId}`)
            .then((res) => res.json().then((data) => ({ ok: res.ok, data })))
            .then(({ ok, data }) => {
                if (ok && data.success) {
                    renderPlan(data.result);
                    setPanelState("result");
                } else {
                    setPanelState("error");
                    $("problemErrorMessage").textContent =
                        data.message || "That saved plan could not be loaded.";
                }
            })
            .catch(() => {
                setPanelState("error");
                $("problemErrorMessage").textContent = "Failed to reach the server.";
            });
    });
}

/**
 * Renders the structured plan into #problemResult.
 * @param {Object} plan
 */
function renderPlan(plan) {
    const container = $("problemResult");
    const parts = [];

    if (plan.needs_more_info && Array.isArray(plan.missing_information) && plan.missing_information.length) {
        parts.push(`
            <div class="plan-alert">
                <div class="plan-alert-title"><i class="bi bi-patch-question"></i> A bit more information would sharpen this plan</div>
                <ul class="plan-alert-list">
                    ${plan.missing_information.map((q) => `<li>${escapeHtml(q)}</li>`).join("")}
                </ul>
            </div>`);
    }

    parts.push(card("bi-eye", "Situation Overview",
        `<p class="mb-0">${escapeHtml(plan.situation_overview || "")}</p>`));

    if (Array.isArray(plan.applicable_laws) && plan.applicable_laws.length) {
        parts.push(card("bi-book", "Laws That May Apply", `
            <ul class="plan-laws">
                ${plan.applicable_laws.map((l) => `
                    <li>
                        <span class="plan-law-name">${escapeHtml(l.law)}</span>
                        <span class="plan-law-relevance">${escapeHtml(l.relevance || "")}</span>
                    </li>`).join("")}
            </ul>`));
    }

    if (Array.isArray(plan.recommended_steps) && plan.recommended_steps.length) {
        parts.push(card("bi-list-ol", "Recommended Steps", `
            <ol class="plan-steps">
                ${plan.recommended_steps.map((s) => `
                    <li class="plan-step">
                        <div class="plan-step-head">
                            <span class="plan-step-title">${escapeHtml(s.action || "")}</span>
                            ${s.timeline ? `<span class="plan-step-timeline">${escapeHtml(s.timeline)}</span>` : ""}
                        </div>
                        ${s.detail ? `<div class="plan-step-detail">${escapeHtml(s.detail)}</div>` : ""}
                    </li>`).join("")}
            </ol>`));
    }

    if (Array.isArray(plan.checklist) && plan.checklist.length) {
        parts.push(card("bi-check2-square", "Action Checklist", `
            <ul class="plan-checklist">
                ${plan.checklist.map((c) => `<li>${escapeHtml(c)}</li>`).join("")}
            </ul>`));
    }

    if (Array.isArray(plan.evidence_needed) && plan.evidence_needed.length) {
        parts.push(card("bi-folder2-open", "Evidence to Collect", `
            <ul class="plan-evidence">
                ${plan.evidence_needed.map((c) => `<li>${escapeHtml(c)}</li>`).join("")}
            </ul>`));
    }

    if (plan.escalation) {
        parts.push(card("bi-arrow-up-right-circle", "If You Need to Escalate",
            `<p class="mb-0">${escapeHtml(plan.escalation)}</p>`));
    }

    if (Array.isArray(plan.verified_links) && plan.verified_links.length) {
        const links = plan.verified_links.map((link) => `
            <a class="plan-link" href="${escapeHtml(link.url)}" target="_blank" rel="noopener noreferrer">
                <span class="plan-link-title"><i class="bi bi-box-arrow-up-right"></i> ${escapeHtml(link.title)}</span>
                <span class="plan-link-desc">${escapeHtml(link.description || "")}</span>
            </a>`).join("");
        parts.push(`
            <div class="plan-card plan-links-card">
                <div class="plan-card-title"><i class="bi bi-patch-check"></i> Official Resources (verified ${escapeHtml(plan.links_verified_on || "")})</div>
                <div class="plan-links">${links}</div>
            </div>`);
    }

    if (plan.disclaimer) {
        parts.push(`
            <div class="plan-disclaimer">
                <i class="bi bi-info-circle-fill"></i>
                <span>${escapeHtml(plan.disclaimer)}</span>
            </div>`);
    }

    container.innerHTML = parts.join("");
}

/** Builds the shared card shell used by every plan section. */
function card(icon, title, bodyHtml) {
    return `
        <div class="plan-card">
            <div class="plan-card-title"><i class="bi ${icon}"></i> ${title}</div>
            <div class="plan-card-body">${bodyHtml}</div>
        </div>`;
}

/** Escapes LLM-provided text before inserting it as HTML. */
function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
}
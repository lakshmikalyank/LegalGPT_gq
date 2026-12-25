/**
 * chat.js
 * Handles document upload, AI chat messaging (streaming NDJSON), the
 * typing animation, and document deletion on the chat page.
 */

let activeDocumentId = "";
let chatInFlight = false;
let uploadInFlight = false;
const deletingDocumentIds = new Set();

document.addEventListener("DOMContentLoaded", () => {
    initDropzone();
    initDocumentSelection();
    initChatInput();
    initDeleteButtons();
    initClearChat();
    loadChatHistory();
});

function escapeChatHtml(value) {
    return String(value == null ? "" : value)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

/**
 * Reads a response body as text and attempts JSON parsing. Never throws
 * on empty/non-JSON bodies (e.g. an HTML error or login page).
 */
async function parseJsonResponse(res) {
    let raw = "";
    try {
        raw = await res.text();
    } catch (err) {
        raw = "";
    }
    let data = null;
    if (raw) {
        try {
            data = JSON.parse(raw);
        } catch (err) {
            data = null;
        }
    }
    return { data, raw };
}

/**
 * Build a user-facing error message for a non-OK / unexpected HTTP
 * response, preferring the backend's JSON message and otherwise using the
 * HTTP status so a server error is not misreported as a network failure.
 */
function errorMessageFromResponse(res, data, fallback) {
    if (data && typeof data === "object") {
        if (typeof data.message === "string" && data.message.trim()) {
            return data.message.trim();
        }
        if (typeof data.error === "string" && data.error.trim()) {
            return data.error.trim();
        }
    }
    if (
        res &&
        res.redirected &&
        typeof res.url === "string" &&
        res.url.indexOf("/login") !== -1
    ) {
        return "Your session has expired. Please refresh the page and log in again.";
    }
    const status = res ? res.status : 0;
    if (status >= 200 && status < 300) {
        return "The server returned an unexpected response. Please refresh the page and try again.";
    }
    if (status === 400) {
        return "The request could not be processed (HTTP 400). Please check your input and try again.";
    }
    if (status === 401 || status === 403) {
        return "You are not authorized to do that, or your session has expired. Please refresh the page and try again.";
    }
    if (status === 404) {
        return "The requested item was not found (HTTP 404).";
    }
    if (status === 413) {
        return "The file is too large for the server to accept (HTTP 413).";
    }
    if (status >= 500) {
        return `The server encountered an error (HTTP ${status}). Please try again.`;
    }
    return `${fallback || "The request failed"} (HTTP ${status}).`;
}

/**
 * Wires up the upload dropzone: click-to-browse, drag-and-drop, and
 * submits the selected file to /upload via fetch.
 */
function initDropzone() {
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("fileInput");

    dropzone.addEventListener("click", () => fileInput.click());

    fileInput.addEventListener("change", () => {
        if (fileInput.files.length > 0) {
            uploadFile(fileInput.files[0]);
        }
    });

    ["dragover", "dragleave", "drop"].forEach((eventName) => {
        dropzone.addEventListener(eventName, (e) => e.preventDefault());
    });

    dropzone.addEventListener("dragover", () => dropzone.classList.add("dragover"));
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
        dropzone.classList.remove("dragover");
        if (e.dataTransfer.files.length > 0) {
            uploadFile(e.dataTransfer.files[0]);
        }
    });
}

/**
 * Uploads a file to the server and refreshes the document list on success.
 * @param {File} file
 */
async function uploadFile(file) {
    const statusDiv = document.getElementById("uploadStatus");
    if (!statusDiv) return;

    if (uploadInFlight) {
        statusDiv.innerHTML = `
            <div class="text-muted small">
                <i class="bi bi-hourglass-split"></i>
                An upload is already in progress. Please wait for it to finish.
            </div>`;
        return;
    }

    uploadInFlight = true;
    const fileInput = document.getElementById("fileInput");
    statusDiv.innerHTML = `
        <div class="d-flex align-items-center text-muted small">
            <div class="spinner-border spinner-border-sm me-2" role="status"></div>
            Uploading and processing "${escapeChatHtml(file.name)}"...
        </div>`;

    const formData = new FormData();
    formData.append("file", file);

    let res;
    try {
        res = await fetch("/upload", { method: "POST", body: formData });
    } catch (networkError) {
        uploadInFlight = false;
        if (fileInput) fileInput.value = "";
        statusDiv.innerHTML = `
            <div class="text-danger small">
                <i class="bi bi-x-circle"></i>
                Could not reach the server. Check your internet connection and try again.
            </div>`;
        return;
    }

    const { data } = await parseJsonResponse(res);
    uploadInFlight = false;
    if (fileInput) fileInput.value = "";

    if (res.ok && data && data.success) {
        statusDiv.innerHTML = `<div class="text-success small"><i class="bi bi-check-circle"></i> ${escapeChatHtml(data.message || "Document uploaded and processed successfully.")}</div>`;
        if (data.document) addDocumentToSidebar(data.document);
        setTimeout(() => {
            const modal = bootstrap.Modal.getInstance(document.getElementById("uploadModal"));
            if (modal) modal.hide();
            statusDiv.innerHTML = "";
        }, 1200);
        return;
    }

    const message = errorMessageFromResponse(res, data, "Upload failed");
    statusDiv.innerHTML = `<div class="text-danger small"><i class="bi bi-x-circle"></i> ${escapeChatHtml(message)}</div>`;
}

/**
 * Appends a newly uploaded document to the sidebar list without a page reload.
 * @param {{id: number, filename: string, file_type: string}} doc
 */
function addDocumentToSidebar(doc) {
    const list = document.getElementById("documentList");
    const emptyMsg = list.querySelector("p");
    if (emptyMsg) emptyMsg.remove();

    const icon = doc.file_type === "pdf" ? "bi-file-earmark-pdf" : (doc.file_type === "docx" ? "bi-file-earmark-word" : "bi-file-earmark-image");
    const item = document.createElement("div");
    item.className = "chat-doc-item";
    item.id = `doc-${doc.id}`;
    item.dataset.docId = doc.id;
    item.innerHTML = `
        <i class="bi ${icon}"></i>
        <span class="text-truncate" style="max-width: 190px;" title="${escapeChatHtml(doc.filename)}">${escapeChatHtml(doc.filename)}</span>
        <i class="bi bi-trash text-danger ms-auto delete-doc-btn" data-doc-id="${escapeChatHtml(doc.id)}"
           style="font-size: 0.8rem;" title="Delete document"></i>
    `;
    list.appendChild(item);

    item.addEventListener("click", (e) => {
        if (!e.target.classList.contains("delete-doc-btn")) selectDocument(doc.id, item);
    });
    item.querySelector(".delete-doc-btn").addEventListener("click", (e) => {
        e.stopPropagation();
        deleteDocument(doc.id, item);
    });
}

/**
 * Sets up click handlers for selecting a document (or "All Documents")
 * to scope chat questions to.
 */
function initDocumentSelection() {
    document.querySelectorAll(".chat-doc-item").forEach((item) => {
        item.addEventListener("click", (e) => {
            if (e.target.classList.contains("delete-doc-btn")) return;
            selectDocument(item.dataset.docId || "", item);
        });
    });
}

/**
 * Marks a document as active in the sidebar and reloads chat history
 * scoped to that document.
 */
function selectDocument(docId, itemEl) {
    activeDocumentId = docId;
    document.querySelectorAll(".chat-doc-item").forEach((el) => el.classList.remove("active"));
    itemEl.classList.add("active");
    loadChatHistory();
}

/**
 * Sets up the chat input box and send button.
 */
function initChatInput() {
    const input = document.getElementById("chatInput");
    const sendBtn = document.getElementById("sendBtn");

    sendBtn.addEventListener("click", sendMessage);
    input.addEventListener("keydown", (e) => {
        if (e.key === "Enter") sendMessage();
    });
}

/**
 * Wires up the Clear Chat button: confirms with the user, deletes the
 * currently displayed chat history (scoped to the active document, or
 * all history if "All Documents" is selected), and clears the chat
 * window immediately on success — no page refresh needed.
 */
function initClearChat() {
    const clearBtn = document.getElementById("clearChatBtn");
    if (!clearBtn) return;

    let clearInFlight = false;
    clearBtn.addEventListener("click", async () => {
        if (clearInFlight) return;

        const confirmed = confirm(
            "Clear this chat history? This cannot be undone. " +
            "Your uploaded documents and their analysis will not be affected."
        );
        if (!confirmed) return;

        clearInFlight = true;
        clearBtn.disabled = true;
        try {
            let res;
            try {
                res = await fetch("/chat/clear", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ document_id: activeDocumentId || null }),
                });
            } catch (networkError) {
                alert("Could not reach the server. Check your internet connection and try again.");
                return;
            }

            const { data } = await parseJsonResponse(res);
            if (res.ok && data && data.success) {
                clearChatWindow();
            } else {
                alert(errorMessageFromResponse(res, data, "Failed to clear chat history"));
            }
        } finally {
            clearInFlight = false;
            clearBtn.disabled = false;
        }
    });
}

/**
 * Empties the chat window and restores the initial empty state, without
 * requiring a page reload.
 */
function clearChatWindow() {
    renderChatEmptyState();
}

function renderChatEmptyState(errorText) {
    const messages = document.getElementById("chatMessages");
    if (!messages) return;
    const detail = errorText
        ? `<p class="text-danger small mt-2 mb-0">${escapeChatHtml(errorText)}</p>`
        : `<p class="mt-2 mb-0">Ask me anything about your uploaded documents.</p>`;
    messages.innerHTML = `
        <div class="text-center text-muted py-5" id="chatEmptyState">
            <i class="bi bi-robot" style="font-size: 2.2rem;"></i>
            ${detail}
        </div>`;
}

/**
 * Sends the current chat input as a question to /chat/ask/stream, shows
 * the typing animation until the first token arrives, updates the answer
 * bubble progressively, and attaches sources + Read Aloud on completion.
 */
async function sendMessage() {
    if (chatInFlight) return;

    const input = document.getElementById("chatInput");
    const sendBtn = document.getElementById("sendBtn");
    const question = input.value.trim();
    if (!question) return;

    chatInFlight = true;
    if (sendBtn) sendBtn.disabled = true;
    if (input) input.disabled = true;

    appendMessage(question, "user");
    input.value = "";
    removeEmptyState();

    const typingEl = appendTypingIndicator();
    let assistantBubble = null;
    let answerText = "";
    let streamDone = false;
    let streamError = null;

    const ensureBubble = () => {
        if (!assistantBubble) {
            if (typingEl.parentNode) typingEl.remove();
            assistantBubble = appendStreamingAssistantBubble();
        }
        return assistantBubble;
    };

    const updateBubble = () => {
        if (!assistantBubble) return;
        const textSpan = assistantBubble.firstElementChild;
        if (textSpan) textSpan.textContent = answerText;
        const messages = document.getElementById("chatMessages");
        if (messages) messages.scrollTop = messages.scrollHeight;
    };

    const handleEvent = (event) => {
        if (!event || typeof event !== "object") return;

        if (event.event === "token") {
            if (typeof event.data === "string" && event.data) {
                ensureBubble();
                answerText += event.data;
                updateBubble();
            }
        } else if (event.event === "done") {
            streamDone = true;
            if (typeof event.answer === "string" && event.answer) {
                answerText = event.answer;
            }
            ensureBubble();
            updateBubble();
            if (answerText) attachSpeakButton(assistantBubble, answerText);
        } else if (event.event === "error") {
            streamError = (typeof event.message === "string" && event.message.trim())
                ? event.message.trim()
                : "Something went wrong. Please try again.";
        }
    };

    try {
        let res;
        try {
            res = await fetch("/chat/ask/stream", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ question, document_id: activeDocumentId || null }),
            });
        } catch (networkError) {
            typingEl.remove();
            appendMessage(
                "Could not reach the server. Check your internet connection and try again.",
                "assistant"
            );
            return;
        }

        if (!res.ok) {
            typingEl.remove();
            const { data } = await parseJsonResponse(res);
            appendMessage(
                errorMessageFromResponse(res, data, "Failed to get an answer"),
                "assistant"
            );
            return;
        }

        const contentType = (res.headers.get("content-type") || "").toLowerCase();
        if (!res.body || contentType.indexOf("application/x-ndjson") === -1) {
            typingEl.remove();
            const { data } = await parseJsonResponse(res);
            appendMessage(
                errorMessageFromResponse(res, data, "The server returned an unexpected response"),
                "assistant"
            );
            return;
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        const processLine = (line) => {
            const trimmed = line.trim();
            if (!trimmed) return;
            let event;
            try {
                event = JSON.parse(trimmed);
            } catch (parseError) {
                streamError = "The server sent an unreadable response. Please try again.";
                return;
            }
            handleEvent(event);
        };

        while (true) {
            const chunk = await reader.read();
            if (chunk.done) break;
            buffer += decoder.decode(chunk.value, { stream: true });
            let newlineIndex;
            while ((newlineIndex = buffer.indexOf("\n")) !== -1) {
                const line = buffer.slice(0, newlineIndex);
                buffer = buffer.slice(newlineIndex + 1);
                processLine(line);
            }
        }
        buffer += decoder.decode();
        if (buffer.trim()) processLine(buffer);

        if (streamError || !streamDone) {
            const message = streamError || "The response was interrupted before it finished. Please try again.";
            if (!assistantBubble) {
                typingEl.remove();
                appendMessage(message, "assistant");
            } else if (!answerText) {
                answerText = message;
                updateBubble();
            } else {
                answerText = `${answerText}\n\n${message}`;
                updateBubble();
            }
            return;
        }

        if (!answerText) {
            const message = "Sorry, I could not generate an answer right now. Please try again.";
            ensureBubble();
            answerText = message;
            updateBubble();
            attachSpeakButton(assistantBubble, answerText);
        }
    } catch (unexpectedError) {
        typingEl.remove();
        if (!assistantBubble) {
            appendMessage(
                "Something went wrong while reading the response. Please try again.",
                "assistant"
            );
        } else {
            answerText = `${answerText}${answerText ? "\n\n" : ""}Something went wrong while reading the response. Please try again.`;
            updateBubble();
        }
    } finally {
        if (typingEl.parentNode) typingEl.remove();
        chatInFlight = false;
        if (sendBtn) sendBtn.disabled = false;
        if (input) input.disabled = false;
        if (input) input.focus();
    }
}

/**
 * Creates an empty assistant bubble that is filled in as stream tokens
 * arrive. Shares the existing chat-bubble markup/classes.
 */
function appendStreamingAssistantBubble() {
    const messages = document.getElementById("chatMessages");
    const bubble = document.createElement("div");
    bubble.className = "chat-bubble assistant";

    const textSpan = document.createElement("span");
    textSpan.textContent = "";
    bubble.appendChild(textSpan);

    messages.appendChild(bubble);
    messages.scrollTop = messages.scrollHeight;
    return bubble;
}

/**
 * Appends citation cards to an assistant bubble (existing markup).
 */
function attachChatSources(bubble, sources) {
    if (!bubble || !Array.isArray(sources) || sources.length === 0) return;
    const existing = bubble.querySelector(".chat-sources");
    if (existing) existing.remove();

    const sourcesEl = document.createElement("div");
    sourcesEl.className = "chat-sources";
    sources.forEach((source, index) => {
        const sourceItem = document.createElement("div");
        sourceItem.className = "chat-source-item";
        const docName = source.filename
            ? `<strong>${escapeChatHtml(source.filename)}</strong>`
            : `<strong>Source #${index + 1}</strong>`;
        sourceItem.innerHTML = `
            <div class="chat-source-header">
                <i class="bi bi-book"></i> ${docName}
                ${source.chunk_index ? `<span class="chat-source-chunk">Chunk #${escapeChatHtml(source.chunk_index)}</span>` : ""}
            </div>
            <div class="chat-source-excerpt">${escapeChatHtml(source.text || "")}</div>
        `;
        sourcesEl.appendChild(sourceItem);
    });
    bubble.appendChild(sourcesEl);
}

/**
 * Appends a Read Aloud button to an assistant bubble.
 */
function attachSpeakButton(bubble, text) {
    if (!bubble || !("speechSynthesis" in window)) return;
    if (bubble.querySelector(".chat-bubble-speak-btn")) return;

    const speakBtn = document.createElement("button");
    speakBtn.className = "chat-bubble-speak-btn";
    speakBtn.title = "Read aloud";
    speakBtn.innerHTML = `<i class="bi bi-volume-up"></i>`;
    speakBtn.addEventListener("click", () => toggleChatMessageSpeech(text, speakBtn));
    bubble.appendChild(speakBtn);
}

/**
 * Appends a chat bubble to the message area and scrolls to the bottom.
 * @param {string} text
 * @param {"user"|"assistant"} sender
 * @param {Array<{document_id: number|null, chunk_index: number, text: string, filename: string|null}>} [sources]
 */
function appendMessage(text, sender, sources) {
    const messages = document.getElementById("chatMessages");
    const bubble = document.createElement("div");
    bubble.className = `chat-bubble ${sender}`;

    const textSpan = document.createElement("span");
    textSpan.textContent = text;
    bubble.appendChild(textSpan);

    if (sender === "assistant") {
        attachChatSources(bubble, sources);
        attachSpeakButton(bubble, text);
    }

    messages.appendChild(bubble);
    messages.scrollTop = messages.scrollHeight;
    return bubble;
}

let activeChatUtteranceBtn = null;

/**
 * Plays or stops Read Aloud for a single chat answer. Stops whichever
 * message is currently playing first, so only one plays at a time.
 */
function toggleChatMessageSpeech(text, btn) {
    const wasActive = btn === activeChatUtteranceBtn;

    window.speechSynthesis.cancel();
    if (activeChatUtteranceBtn) {
        activeChatUtteranceBtn.classList.remove("speaking");
        activeChatUtteranceBtn.innerHTML = `<i class="bi bi-volume-up"></i>`;
        activeChatUtteranceBtn = null;
    }

    if (wasActive) return;

    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = "en-US";
    utterance.onend = () => {
        if (activeChatUtteranceBtn === btn) {
            btn.classList.remove("speaking");
            btn.innerHTML = `<i class="bi bi-volume-up"></i>`;
            activeChatUtteranceBtn = null;
        }
    };

    btn.classList.add("speaking");
    btn.innerHTML = `<i class="bi bi-stop-fill"></i>`;
    activeChatUtteranceBtn = btn;
    window.speechSynthesis.speak(utterance);
}

/**
 * Appends an animated "assistant is typing" indicator bubble.
 * @returns {HTMLElement} The indicator element, so it can be removed later.
 */
function appendTypingIndicator() {
    const messages = document.getElementById("chatMessages");
    const bubble = document.createElement("div");
    bubble.className = "chat-bubble assistant typing-indicator";
    bubble.innerHTML = "<span></span><span></span><span></span>";
    messages.appendChild(bubble);
    messages.scrollTop = messages.scrollHeight;
    return bubble;
}

/**
 * Hides the "ask me anything" empty state once the conversation starts.
 */
function removeEmptyState() {
    const emptyState = document.getElementById("chatEmptyState");
    if (emptyState) emptyState.remove();
}

/**
 * Loads and renders chat history, optionally scoped to the active document.
 */
async function loadChatHistory() {
    const messages = document.getElementById("chatMessages");
    const url = activeDocumentId
        ? `/chat/history?document_id=${encodeURIComponent(activeDocumentId)}`
        : "/chat/history";

    let res;
    try {
        res = await fetch(url);
    } catch (networkError) {
        renderChatEmptyState(
            "Could not reach the server to load chat history. Please refresh the page and try again."
        );
        return;
    }

    const { data } = await parseJsonResponse(res);
    if (!res.ok || !data || !data.success) {
        renderChatEmptyState(
            errorMessageFromResponse(res, data, "Could not load chat history")
        );
        return;
    }

    messages.innerHTML = "";
    const history = Array.isArray(data.history) ? data.history : [];
    if (history.length === 0) {
        renderChatEmptyState();
        return;
    }
    history.forEach((entry) => {
        appendMessage(entry.question, "user");
        appendMessage(entry.answer, "assistant");
    });
}

/**
 * Wires up delete buttons for documents already present at page load.
 */
function initDeleteButtons() {
    document.querySelectorAll(".delete-doc-btn").forEach((btn) => {
        btn.addEventListener("click", (e) => {
            e.stopPropagation();
            const docId = btn.dataset.docId;
            const item = document.getElementById(`doc-${docId}`);
            deleteDocument(docId, item);
        });
    });
}

/**
 * Deletes a document after confirmation and removes it from the sidebar.
 */
async function deleteDocument(docId, itemEl) {
    const key = String(docId);
    if (deletingDocumentIds.has(key)) return;
    if (!confirm("Delete this document? This cannot be undone.")) return;

    deletingDocumentIds.add(key);
    try {
        let res;
        try {
            res = await fetch(`/documents/${docId}/delete`, { method: "POST" });
        } catch (networkError) {
            alert("Could not reach the server. Check your internet connection and try again.");
            return;
        }

        const { data } = await parseJsonResponse(res);
        if (res.ok && data && data.success) {
            if (itemEl) itemEl.remove();
            if (activeDocumentId == docId) {
                activeDocumentId = "";
                loadChatHistory();
            }
        } else {
            alert(errorMessageFromResponse(res, data, "Failed to delete document"));
        }
    } finally {
        deletingDocumentIds.delete(key);
    }
}

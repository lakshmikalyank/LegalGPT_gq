/**
 * uploads.js
 * Handles the upload dropzone and document deletion on the
 * document management page (uploads.html).
 */

let uploadInFlight = false;
const deletingUploadDocIds = new Set();

document.addEventListener("DOMContentLoaded", () => {
    initDropzone();
    initDeleteButtons();
});

function escapeUploadHtml(value) {
    return String(value == null ? "" : value)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

async function parseUploadResponse(res) {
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

function uploadErrorMessageFromResponse(res, data, fallback) {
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
        return "The request could not be processed (HTTP 400). Please check the file and try again.";
    }
    if (status === 401 || status === 403) {
        return "You are not authorized to upload, or your session has expired. Please refresh the page and log in again.";
    }
    if (status === 413) {
        return "The file is too large for the server to accept (HTTP 413).";
    }
    if (status >= 500) {
        return `The server encountered an error (HTTP ${status}). Please try again.`;
    }
    return `${fallback || "Upload failed"} (HTTP ${status}).`;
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
 * Uploads a file to the server. On success, reloads the page so the
 * new document appears in the paginated table with accurate stats.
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
            Uploading and processing "${escapeUploadHtml(file.name)}"...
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

    const { data } = await parseUploadResponse(res);
    uploadInFlight = false;
    if (fileInput) fileInput.value = "";

    if (res.ok && data && data.success) {
        statusDiv.innerHTML = `<div class="text-success small"><i class="bi bi-check-circle"></i> ${escapeUploadHtml(data.message || "Document uploaded and processed successfully.")}</div>`;
        setTimeout(() => window.location.reload(), 900);
        return;
    }

    const message = uploadErrorMessageFromResponse(res, data, "Upload failed");
    statusDiv.innerHTML = `<div class="text-danger small"><i class="bi bi-x-circle"></i> ${escapeUploadHtml(message)}</div>`;
}

/**
 * Wires up delete buttons for each document row in the table.
 */
function initDeleteButtons() {
    document.querySelectorAll(".delete-upload-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            const docId = btn.dataset.docId;
            if (btn.disabled) return;
            deleteDocument(docId, btn);
        });
    });
}

/**
 * Deletes a document after confirmation and removes its table row.
 * @param {string|number} docId
 * @param {HTMLElement} [btn]
 */
async function deleteDocument(docId, btn) {
    const key = String(docId);
    if (deletingUploadDocIds.has(key)) return;
    if (!confirm("Delete this document? This cannot be undone.")) return;

    deletingUploadDocIds.add(key);
    if (btn) btn.disabled = true;
    try {
        let res;
        try {
            res = await fetch(`/documents/${docId}/delete`, { method: "POST" });
        } catch (networkError) {
            alert("Could not reach the server. Check your internet connection and try again.");
            return;
        }

        const { data } = await parseUploadResponse(res);
        if (res.ok && data && data.success) {
            const row = document.getElementById(`row-doc-${docId}`);
            if (row) row.remove();
        } else {
            alert(uploadErrorMessageFromResponse(res, data, "Failed to delete document"));
        }
    } finally {
        deletingUploadDocIds.delete(key);
        if (btn) btn.disabled = false;
    }
}

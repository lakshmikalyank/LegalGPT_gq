"""
app/services/rag_service.py

RAG pipeline: text extraction, chunking, embedding, vector storage
(ChromaDB), and question answering via LangChain + Ollama (local Qwen),
or via the existing Groq integration when CHAT_PROVIDER=groq.
"""

import contextvars
import io
import json
import logging
import os
import threading

import pdfplumber
import docx

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from config import Config



logger = logging.getLogger(__name__)


class DocumentExtractionError(ValueError):
    """Raised when text cannot be extracted; str(exc) is user-displayable."""


class OllamaServiceError(Exception):
    """
    Raised when an Ollama call fails — Ollama not running, model not
    pulled, or another runtime error.

    Carries a ready-to-display friendly message (str(exc)) so callers
    (routes) can surface it directly to the user instead of a generic
    500, and so they know NOT to cache the result as a real response.
    """
    pass


class EmbeddingServiceError(RuntimeError):
    """
    Raised when the local embedding model cannot be initialized/loaded.

    Carries a user-displayable message; detailed diagnostics are logged
    server-side by the service that raised it.
    """
    pass


class EmbeddingGenerationError(EmbeddingServiceError):
    """Raised when embeddings for document chunks cannot be generated."""


class VectorStoreError(RuntimeError):
    """
    Raised when the Chroma vector store cannot be opened or updated.

    Carries a user-displayable message; the original exception is logged
    server-side and chained via __cause__.
    """
    pass


_embedding_function = None
_vectorstore = None
_embedding_lock = threading.Lock()
_vectorstore_lock = threading.Lock()

# EasyOCR readers are loaded lazily (only on first actual OCR use:
# an image upload, or a scanned/image-only PDF page) rather than at
# module-import time. Loading them eagerly at import time means every
# gunicorn worker process loads PyTorch + OCR model weights before
# serving a single request, which previously exceeded Render's 512MB
# free-tier memory limit during deploy.
_ocr_readers = {}


def _get_ocr_reader(langs):
    """
    Return a lazily-initialized, cached EasyOCR reader for the given
    language list. Only loads EasyOCR's PyTorch-backed models the first
    time OCR is actually needed, not at application startup.
    """
    key = tuple(langs)
    if key not in _ocr_readers:
        try:
            import easyocr  # lazy: importing it loads PyTorch
        except ImportError as exc:
            raise DocumentExtractionError(
                "Image text recognition (OCR) is not available on this server."
            ) from exc
        _ocr_readers[key] = easyocr.Reader(
            list(langs),
            gpu=False,
            model_storage_directory=os.path.join(Config.MODEL_CACHE_DIR, "easyocr"),
        )
    return _ocr_readers[key]

RAG_PROMPT_TEMPLATE = """You are a legal assistant helping a user understand their uploaded documents.
Use the following context extracted from the document(s) to answer the question.
If the answer is not found in the context, say so clearly instead of guessing.
Do not invent facts, legal sections, quotes or document references that are not
present in the context.

Context:
{context}

Question:
{question}

Answer:"""

def get_embedding_function():
    """
    Return a lazily-initialized, cached embedding function.

    Default backend "sentence-transformers" runs all-MiniLM-L6-v2 locally.
    Optional EMBEDDING_BACKEND=fastembed uses ONNX Runtime without PyTorch
    (requires `pip install fastembed`).

    The model cache directory is pinned explicitly to Config.MODEL_CACHE_DIR
    so the same cache is used regardless of the process environment, and
    initialization is thread-safe and cached (the model is never rebuilt
    per request).
    """
    global _embedding_function
    if _embedding_function is not None:
        return _embedding_function

    with _embedding_lock:
        if _embedding_function is not None:
            return _embedding_function

        name = Config.EMBEDDING_MODEL_NAME
        cache_dir = Config.MODEL_CACHE_DIR
        try:
            if Config.EMBEDDING_BACKEND == "sentence-transformers":
                from langchain_community.embeddings import SentenceTransformerEmbeddings

                _embedding_function = SentenceTransformerEmbeddings(
                    model_name=name,
                    cache_folder=cache_dir,
                )
            else:
                from langchain_community.embeddings import FastEmbedEmbeddings

                model_name = name if "/" in name else "sentence-transformers/" + name
                _embedding_function = FastEmbedEmbeddings(
                    model_name=model_name,
                    cache_dir=os.path.join(cache_dir, "fastembed"),
                    threads=1,
                )
        except Exception as exc:
            logger.exception(
                "Failed to initialize embedding model (backend=%s, model=%s, cache=%s)",
                Config.EMBEDDING_BACKEND,
                name,
                cache_dir,
            )
            raise EmbeddingServiceError(
                f"The document embedding model '{name}' could not be loaded "
                "on the server. Please try again later; if the problem "
                "persists, ask the administrator to check the server logs."
            ) from exc

        return _embedding_function


def get_vectorstore():
    """
    Return a lazily-initialized, cached persistent Chroma vector store.

    Raises:
        EmbeddingServiceError: If the embedding model cannot be loaded.
        VectorStoreError: If the Chroma collection cannot be opened.
    """
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore

    with _vectorstore_lock:
        if _vectorstore is not None:
            return _vectorstore

        embedding_function = get_embedding_function()
        try:
            _vectorstore = Chroma(
                collection_name=Config.CHROMA_COLLECTION_NAME,
                embedding_function=embedding_function,
                persist_directory=Config.CHROMA_DB_DIR,
            )
        except Exception as exc:
            logger.exception(
                "Failed to initialize vector store (collection=%s, path=%s)",
                Config.CHROMA_COLLECTION_NAME,
                Config.CHROMA_DB_DIR,
            )
            raise VectorStoreError(
                "The document search index could not be opened right now. "
                "Please try again later; if the problem persists, ask the "
                "administrator to check the server logs."
            ) from exc

        return _vectorstore

_llm_cache = {}  # (model_name, is_translation) -> Ollama instance, built lazily

# ==========================================================================
# Ollama error classification + friendly messaging
# ==========================================================================
OLLAMA_ERROR_NOT_RUNNING = "not_running"
OLLAMA_ERROR_MODEL_MISSING = "model_missing"
OLLAMA_ERROR_UNKNOWN = "unknown"


def _classify_ollama_error(exc):
    """Classify an Ollama/LangChain exception by its message/type."""
    if exc is None:
        return OLLAMA_ERROR_UNKNOWN
    text = f"{type(exc).__name__} {exc}".lower()
    if "not found" in text and "model" in text:
        return OLLAMA_ERROR_MODEL_MISSING
    if any(k in text for k in (
        "connection refused", "connecterror", "connectionerror",
        "failed to connect", "max retries", "connection error",
        "timed out", "timeout", "name or service not known",
    )):
        return OLLAMA_ERROR_NOT_RUNNING
    return OLLAMA_ERROR_UNKNOWN


def _friendly_ollama_message(exc):
    """Return a user-displayable message for a failed Ollama call."""
    from app.services.groq_service import GroqServiceError  # avoids a cycle

    if isinstance(exc, GroqServiceError):
        return str(exc)  # already friendly and provider-specific
    if isinstance(exc, (EmbeddingServiceError, VectorStoreError)):
        return str(exc)  # already friendly (embedding/index failure)
    category = _classify_ollama_error(exc)
    if category == OLLAMA_ERROR_NOT_RUNNING:
        return (
            "The local AI model (Ollama) is not reachable. Please make sure "
            f"Ollama is running at {Config.OLLAMA_BASE_URL} and try again."
        )
    if category == OLLAMA_ERROR_MODEL_MISSING:
        return (
            f"The Ollama model '{Config.OLLAMA_MODEL_NAME}' is not installed. "
            f"Run: ollama pull {Config.OLLAMA_MODEL_NAME}"
        )
    return (
        "Sorry, I could not generate an answer right now. "
        "Please make sure Ollama is running and try again."
    )


def _build_llm(model_name, is_translation=False, num_predict=None):
    """
    Construct (and cache) an Ollama LLM client for a given model name.

    Args:
        model_name (str): The Ollama model to use.
        is_translation (bool): Selects the translation-model variant
            (part of the cache key).
        num_predict (int, optional): Per-call generation budget. Defaults
            to Config.OLLAMA_NUM_PREDICT (suited to short chat answers).
            Structured-JSON calls pass Config.OLLAMA_JSON_NUM_PREDICT so
            long JSON objects are not truncated mid-generation.

    Returns:
        Ollama: Cached LangChain Ollama client with the requested settings.
    """
    from app.services import groq_service  # local import avoids a cycle

    if groq_service.is_global():
        # The OLLAMA_*_NUM_PREDICT budgets are tuned for a small local
        # model; Groq uses GROQ_NUM_PREDICT so documents are not cut off.
        return groq_service.SharedLLM(is_translation)

    budget = num_predict or Config.OLLAMA_NUM_PREDICT
    num_ctx = getattr(Config, "OLLAMA_NUM_CTX", 0) or None
    keep_alive = getattr(Config, "OLLAMA_KEEP_ALIVE", None)
    key = (model_name, is_translation, budget, num_ctx, keep_alive)
    if key not in _llm_cache:
        extra = {"num_ctx": num_ctx} if num_ctx else {}
        if keep_alive:
            extra["keep_alive"] = keep_alive
        _llm_cache[key] = Ollama(
            base_url=Config.OLLAMA_BASE_URL,
            model=model_name,
            temperature=0.2,
            num_predict=budget,
            **extra,
        )
    return _llm_cache[key]


def get_llm():
    """Return the Ollama LLM for RAG Q&A and document analysis."""
    return _build_llm(Config.OLLAMA_MODEL_NAME)


def get_translation_llm():
    """
    Return the Ollama LLM for translation, using
    Config.OLLAMA_TRANSLATION_MODEL_NAME (defaults to the same model as
    get_llm() unless explicitly overridden).
    """
    return _build_llm(Config.OLLAMA_TRANSLATION_MODEL_NAME, is_translation=True)


def _call_llm_with_resilience(build_call, is_translation=False, num_predict=None):
    """
    Run `build_call(llm)` against the configured Ollama model.

    Args:
        build_call (Callable): Receives the LLM and performs the call.
        is_translation (bool): Use the translation model instead of the
            primary one.
        num_predict (int, optional): Override the generation budget for
            this call (JSON-heavy features pass the larger budget so
            their output is not cut off mid-object).

    Returns:
        tuple[Any, str | None]: (result, None) on success, or
            (None, friendly_error_message) if the call failed.
    """
    model_name = (
        Config.OLLAMA_TRANSLATION_MODEL_NAME
        if is_translation
        else Config.OLLAMA_MODEL_NAME
    )
    try:
        llm = _build_llm(
            model_name, is_translation=is_translation, num_predict=num_predict
        )
        return build_call(llm), None
    except Exception as exc:
        logger.warning(
            "LLM call failed (ollama model=%s, category=%s): %s",
            model_name, _classify_ollama_error(exc), exc,
        )
        return None, _friendly_ollama_message(exc)


def _llm_text(response):
    """
    Extract plain text from an LLM response.

    The Ollama LLM returns a plain string, but this also handles
    the list-of-parts shape LangChain chat models can use in general, so downstream parsing code can keep calling
    .strip() / json.loads() on the result unchanged either way.
    """
    content = getattr(response, "content", response)

    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and "text" in part:
                parts.append(part["text"])
        return "".join(parts)

    return content if isinstance(content, str) else str(content)


def extract_text_from_pdf(file_path):
    """
    Extract all text from a PDF file using pdfplumber.

    If pdfplumber finds little or no text (a scanned/image-only PDF,
    common for scanned government/legal documents), falls back to
    rendering each page to an image and running OCR on it, reusing the
    same EasyOCR readers as extract_text_from_image().
    """
    text_parts = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
            # Free per-page caches so memory doesn't grow with page count.
            try:
                page.flush_cache()
            except Exception:
                pass
    extracted = "\n".join(text_parts)

    # Heuristic: a PDF with real, extractable text almost always yields
    # much more than a handful of characters. A very short/empty result
    # strongly suggests the PDF is scanned images with no text layer.
    if len(extracted.strip()) < 30:
        ocr_text = _extract_text_from_scanned_pdf(file_path)
        if ocr_text.strip():
            return ocr_text

    if not extracted.strip():
        raise DocumentExtractionError(
            "No readable text was found in this PDF (it may be a blank or "
            "unreadable scan). Try a clearer scan or a text-based PDF."
        )
    return extracted


def _extract_text_from_scanned_pdf(file_path):
    """
    Render each page of a scanned/image-only PDF to an image and run
    OCR on it. Uses PyMuPDF (fitz) for rasterization since it needs no
    external system binary (unlike pdf2image/poppler), which matters
    for a constrained hosting environment like Render.
    """
    try:
        import fitz  # PyMuPDF; imported lazily so it only costs memory
                      # when a scanned document actually needs OCR.
    except ImportError:
        logger.exception(
            "PyMuPDF (pymupdf) is not installed; cannot OCR scanned PDFs."
        )
        return ""

    text_parts = []
    try:
        doc = fitz.open(file_path)
        try:
            max_pages = Config.OCR_MAX_PDF_PAGES
            for page_number, page in enumerate(doc):
                if page_number >= max_pages:
                    logger.warning(
                        "Scanned PDF has more than %s pages; only the first "
                        "%s were OCR'd.", max_pages, max_pages,
                    )
                    break
                # 200 DPI is a reasonable balance of OCR accuracy vs.
                # memory/time for a memory-constrained deployment.
                pix = page.get_pixmap(dpi=200)
                image_bytes = pix.tobytes("png")
                page_text = _ocr_image_bytes(image_bytes)
                if page_text:
                    text_parts.append(page_text)
        finally:
            doc.close()
    except DocumentExtractionError:
        raise
    except Exception:
        logger.exception("Failed to OCR scanned PDF at %s", file_path)
        return ""

    return "\n".join(text_parts)


def _ocr_image_bytes(image_bytes):
    """Run local EasyOCR on raw image bytes (no external API)."""
    text = []
    for langs in Config.OCR_LANGUAGE_GROUPS:
        text.extend(_get_ocr_reader(langs).readtext(image_bytes, detail=0))
    text = list(dict.fromkeys(text))
    return "\n".join(text)


def extract_text_from_docx(file_path):
    """Extract all text from a DOCX file using python-docx."""
    try:
        document = docx.Document(file_path)
    except Exception as exc:
        raise DocumentExtractionError(
            "This DOCX file could not be opened. It may be corrupted or "
            "password-protected."
        ) from exc
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    if not parts:
        raise DocumentExtractionError("No readable text was found in this DOCX file.")
    return "\n".join(parts)

def extract_text_from_image(file_path):
    """
    OCR a JPG/JPEG (or PNG) image. The image is validated and normalised
    with Pillow first; raises DocumentExtractionError with a clear message
    for unreadable/oversized images or when no text is detected.
    """
    try:
        from PIL import Image, ImageOps

        with Image.open(file_path) as img:
            img.verify()
        with Image.open(file_path) as img:
            if img.width * img.height > Config.OCR_MAX_IMAGE_PIXELS:
                raise DocumentExtractionError(
                    "This image is too large to process. Please upload a smaller image."
                )
            img = ImageOps.exif_transpose(img).convert("RGB")
            side = Config.OCR_MAX_IMAGE_SIDE
            if max(img.size) > side:
                img.thumbnail((side, side))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
    except DocumentExtractionError:
        raise
    except Exception as exc:
        raise DocumentExtractionError(
            "This image could not be read. It may be corrupted or not a valid JPG."
        ) from exc

    try:
        text = _ocr_image_bytes(buf.getvalue())
    except DocumentExtractionError:
        raise
    except Exception as exc:
        logger.exception("OCR failed for %s", file_path)
        raise DocumentExtractionError(
            "Text recognition failed for this image. Please try again later."
        ) from exc

    if not text.strip():
        raise DocumentExtractionError(
            "No readable text was found in this image. Upload a clearer, "
            "well-lit photo or scan of the document."
        )
    return text


def extract_text(file_path, file_type):
    """
    Extract text from a document based on its file type.

    Args:
        file_path (str): Path to the file on disk.
        file_type (str): "pdf", "docx", "jpg", "jpeg" or "png".

    Returns:
        str: Extracted plain text.

    Raises:
        ValueError: If file_type is unsupported.
    """
    if file_type == "pdf":
       return extract_text_from_pdf(file_path)

    if file_type == "docx":
       return extract_text_from_docx(file_path)

    if file_type in ["jpg", "jpeg", "png"]:
       return extract_text_from_image(file_path)

    raise ValueError(f"Unsupported file type: {file_type}")
def chunk_text(text):
    """Split raw text into overlapping chunks suitable for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP,
        length_function=len,
    )
    return splitter.split_text(text)


def _embed_texts(embedding_function, texts):
    """
    Generate embeddings for a batch of chunks.

    Raises:
        EmbeddingGenerationError: With a user-displayable message when the
            embedding model fails or returns an unexpected number of vectors.
    """
    try:
        embeddings = embedding_function.embed_documents(list(texts))
    except Exception as exc:
        logger.exception(
            "Embedding generation failed for a batch of %d chunk(s)", len(texts)
        )
        raise EmbeddingGenerationError(
            "The document text could not be converted into searchable "
            "embeddings. Please try again; if the problem persists, ask the "
            "administrator to check the server logs."
        ) from exc

    try:
        vector_count = len(embeddings)
    except TypeError:
        vector_count = -1
    if vector_count != len(texts):
        logger.error(
            "Embedding generation returned an unexpected result for %d "
            "chunk(s): got %r",
            len(texts),
            vector_count if vector_count >= 0 else type(embeddings).__name__,
        )
        raise EmbeddingGenerationError(
            "The document text could not be converted into searchable "
            "embeddings. Please try again."
        )
    return embeddings


def _cleanup_partial_chunks(collection, vectorstore, ids, document_id):
    """Best-effort removal of chunks written during a failed index attempt."""
    if not ids:
        return
    try:
        collection.delete(ids=list(ids))
    except Exception:
        logger.exception(
            "Failed to clean up %d partial chunk(s) for document_id=%s",
            len(ids), document_id,
        )
        return
    try:
        if hasattr(vectorstore, "persist"):
            vectorstore.persist()
    except Exception:
        logger.exception(
            "Failed to persist cleanup of partial chunks for document_id=%s",
            document_id,
        )


def index_document(document_id, user_id, text):
    """
    Chunk document text and store the resulting embeddings in ChromaDB.

    Each chunk is tagged with document_id/user_id metadata so retrieval
    can later be scoped to a specific document or user.

    Embeddings are generated up front with the shared embedding function
    (keeping embedding failures distinct from vector-store failures), and
    any chunks written by a failed attempt are removed so a partial index
    never remains behind.

    Raises:
        EmbeddingServiceError: If the embedding model cannot be loaded.
        EmbeddingGenerationError: If chunk embeddings cannot be generated.
        VectorStoreError: If the vector store cannot be opened/updated.

    Returns:
        int: Number of chunks indexed.
    """
    chunks = chunk_text(text)
    if not chunks:
        logger.warning("No text extracted for document_id=%s", document_id)
        return 0

    metadatas = [
        {"document_id": str(document_id), "user_id": str(user_id), "chunk_index": i}
        for i in range(len(chunks))
    ]
    ids = [f"doc{document_id}_chunk{i}" for i in range(len(chunks))]

    vectorstore = get_vectorstore()
    embedding_function = get_embedding_function()
    collection = getattr(vectorstore, "_collection", None)
    if collection is None:
        logger.error(
            "Vector store has no underlying collection (document_id=%s, type=%s)",
            document_id, type(vectorstore).__name__,
        )
        raise VectorStoreError(
            "The document could not be added to the search index. Please try again."
        )

    # Embed in small batches to keep peak memory low (one big batch through
    # the ONNX model is what pushes a 512MB instance over its limit).
    batch = 16
    indexed_ids = []
    try:
        for start in range(0, len(chunks), batch):
            batch_chunks = chunks[start:start + batch]
            batch_ids = ids[start:start + batch]
            batch_embeddings = _embed_texts(embedding_function, batch_chunks)
            try:
                collection.upsert(
                    ids=batch_ids,
                    embeddings=batch_embeddings,
                    metadatas=metadatas[start:start + batch],
                    documents=batch_chunks,
                )
            except Exception:
                # A failed batch may itself have been partially written;
                # include its ids in cleanup so nothing is left orphaned.
                indexed_ids.extend(batch_ids)
                raise
            indexed_ids.extend(batch_ids)

        # Explicitly persist to disk. Depending on the installed chromadb/
        # langchain_community version, writes may otherwise only live in
        # memory for the current process and be lost on the next request
        # or app restart, causing analyze_document() to later find nothing
        # for a document that was actually uploaded successfully.
        if hasattr(vectorstore, "persist"):
            vectorstore.persist()
    except EmbeddingGenerationError:
        _cleanup_partial_chunks(collection, vectorstore, indexed_ids, document_id)
        raise
    except Exception as exc:
        logger.exception(
            "Failed to index document_id=%s (%d chunk(s)) into the vector store",
            document_id, len(chunks),
        )
        _cleanup_partial_chunks(collection, vectorstore, indexed_ids, document_id)
        if isinstance(exc, VectorStoreError):
            raise
        raise VectorStoreError(
            "The document could not be added to the search index. Please "
            "try again; if the problem persists, ask the administrator to "
            "check the server logs."
        ) from exc

    logger.info("Indexed %d chunks for document_id=%s", len(chunks), document_id)
    return len(chunks)


def delete_document_embeddings(document_id):
    """Remove all vector store entries belonging to a given document."""
    vectorstore = get_vectorstore()
    try:
        vectorstore._collection.delete(where={"document_id": str(document_id)})

        if hasattr(vectorstore, "persist"):
            vectorstore.persist()
    except Exception as exc:
        logger.exception("Failed to delete embeddings for document_id=%s", document_id)
        raise VectorStoreError(
            "The document's search index entries could not be removed. "
            "Please try again."
        ) from exc

    logger.info("Deleted embeddings for document_id=%s", document_id)


def _source_from_document(doc, user_id):
    """
    Build a citation-ready source descriptor from a retrieved LangChain
    Document.

    Args:
        doc: A LangChain Document returned by the retriever. Its metadata
            carries document_id / user_id / chunk_index set at indexing time.
        user_id (int): The requesting user's ID (for access scoping).

    Returns:
        dict: {"document_id", "user_id", "chunk_index", "text"} — the text
            is the retrieved chunk excerpt used to ground the answer, and
            chunk_index locates the passage inside the source document.
    """
    meta = getattr(doc, "metadata", None) or {}
    doc_id = meta.get("document_id")
    chunk_index = meta.get("chunk_index")

    source = {
        "document_id": int(doc_id) if str(doc_id).isdigit() else None,
        "user_id": int(user_id) if str(user_id).isdigit() else None,
        "chunk_index": int(chunk_index) if str(chunk_index).isdigit() else 0,
        "text": (getattr(doc, "page_content", None) or "").strip(),
    }
    return source


def _sources_from_source_documents(source_docs, user_id):
    """
    Normalize the source documents returned by the RetrievalQA chain into
    a plain, JSON-serializable citation list (highest-ranked first).

    Args:
        source_docs: The list of Documents returned by the retriever
            (empty when nothing relevant was found).
        user_id (int): ID of the requesting user.

    Returns:
        list[dict]: Citation descriptors, possibly empty when retrieval
            found no supporting content for the question.
    """
    sources = []
    for doc in source_docs or []:
        source = _source_from_document(doc, user_id)
        # Resolve the original filename for display purposes (the raw chunk
        # metadata only carries numeric ids).
        if source["document_id"] is not None:
            try:
                from app.models import Document  # local import avoids cycles

                owner = Document.query.filter_by(id=source["document_id"]).first()
                if owner is not None:
                    source["filename"] = owner.original_filename
            except Exception:
                source["filename"] = None
        sources.append(source)
    return sources


_NO_CONTEXT_ANSWER = (
    "I could not find any relevant content in your uploaded "
    "documents to answer this question. Please try rephrasing the "
    "question or upload a document that covers it."
)

_RETRIEVAL_ERROR_ANSWER = (
    "Sorry, I could not retrieve relevant content from your "
    "uploaded documents right now. Please try again."
)

_GENERIC_CHAT_ERROR = (
    "Sorry, I could not generate an answer right now. Please try again."
)


def _build_retriever(user_id, document_id=None):
    """
    Build the user/document-scoped Chroma retriever shared by blocking
    and streaming AI chat (same where-filter and top-K as before).
    """
    vectorstore = get_vectorstore()

    where_filter = {"user_id": str(user_id)}
    if document_id is not None:
        where_filter = {
            "$and": [
                {"user_id": str(user_id)},
                {"document_id": str(document_id)},
            ]
        }

    return vectorstore.as_retriever(
        search_kwargs={"k": Config.RETRIEVER_TOP_K, "filter": where_filter}
    )


def _build_rag_prompt(context, question):
    """Build the exact RAG prompt shared by blocking and streaming chat."""
    return RAG_PROMPT_TEMPLATE.format(context=context, question=question)


def _context_from_documents(source_docs):
    """Join retrieved chunk texts into the prompt context block."""
    return "\n\n".join(
        (getattr(doc, "page_content", None) or "") for doc in source_docs or []
    )


def answer_question(question, user_id, document_id=None):
    """
    Run the RAG pipeline to answer a question using indexed documents.

    Retrieval is scoped to the requesting user, and optionally further
    scoped to a single document. The answer is grounded in the retrieved
    chunks; source citations are returned alongside it so the UI can show
    exactly which document/chunk the answer rests on.

    Args:
        question (str): The user's natural-language question.
        user_id (int): ID of the requesting user (for access scoping).
        document_id (int, optional): Restrict retrieval to one document.

    Returns:
        dict: {"answer": str, "sources": list[dict]}. "answer" carries the
            generated answer, or a friendly error message when the
            configured model/embedding/index could not be reached.
            "sources" lists the retrieved chunks the answer was grounded
            in; it is empty when no relevant content was found (the answer
            should then reflect that).
    """
    from app.services import groq_service  # local import avoids a cycle

    try:
        retriever = _build_retriever(user_id, document_id)
    except (EmbeddingServiceError, VectorStoreError) as exc:
        logger.error("AI chat retrieval setup failed: %s", exc)
        return {"answer": _RETRIEVAL_ERROR_ANSWER, "sources": []}
    except Exception:
        logger.exception("AI chat retrieval setup failed unexpectedly")
        return {"answer": _RETRIEVAL_ERROR_ANSWER, "sources": []}

    if groq_service.is_chat_enabled():
        # Cloud path for AI Chat only (CHAT_PROVIDER=groq or AI_PROVIDER=groq).
        # Retrieval still uses the same user/document-scoped Chroma
        # retriever, the same RAG prompt template, and the same
        # source-citation list; only the LLM generating the answer changes.
        try:
            source_docs = retriever.invoke(question)
        except Exception:
            logger.exception("Document retrieval failed during AI chat")
            return {"answer": _RETRIEVAL_ERROR_ANSWER, "sources": []}

        context = _context_from_documents(source_docs)
        groq_prompt = _build_rag_prompt(context, question)
        try:
            answer = groq_service.complete_chat(groq_prompt).strip()
        except groq_service.GroqServiceError as exc:
            logger.warning("Groq chat generation failed: %s", exc)
            return {"answer": str(exc), "sources": []}
        except Exception:
            logger.exception("Unexpected error during Groq chat generation")
            return {"answer": _GENERIC_CHAT_ERROR, "sources": []}

        sources = _sources_from_source_documents(source_docs, user_id)
        if not sources:
            # Same no-context safeguard as the local Ollama path: never
            # let an answer sound grounded when nothing was retrieved.
            answer = _NO_CONTEXT_ANSWER
        return {"answer": answer, "sources": sources}

    prompt = PromptTemplate(
        template=RAG_PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )

    def build_call(llm):
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True,
        )
        return qa_chain.invoke({"query": question})

    result, error_message = _call_llm_with_resilience(build_call)
    if error_message:
        return {"answer": error_message, "sources": []}

    answer = (result.get("result") or "").strip()
    sources = _sources_from_source_documents(
        result.get("source_documents"), user_id
    )

    if not sources:
        # Nothing was retrieved that matched the question. Make sure the
        # answer itself reflects the lack of supporting content instead of
        # sounding authoritative about a source that does not exist.
        answer = _NO_CONTEXT_ANSWER

    return {"answer": answer, "sources": sources}


def stream_answer_question(question, user_id, document_id=None):
    """
    Stream a RAG answer as ("event", payload) tuples.

    Events:
        ("token", str): Incremental answer text. The Groq path streams
            model tokens; the local Ollama path emits the completed
            answer as a single token.
        ("done", {"answer": str, "sources": list[dict]}): Terminal success
            event with the full answer and its citations.
        ("error", str): Terminal user-displayable error message.

    Retrieval scoping (user_id + optional document_id) and top-K are the
    same as answer_question(). When Groq is enabled, retrieved chunks are
    used to build the same RAG_PROMPT_TEMPLATE prompt and the answer is
    streamed token-by-token from groq_service.stream_chat().
    """
    from app.services import groq_service  # local import avoids a cycle

    if not groq_service.is_chat_enabled():
        # Local Ollama path: reuse the existing blocking pipeline and emit
        # its result as one token followed by the done event.
        try:
            result = answer_question(
                question=question, user_id=user_id, document_id=document_id
            )
            answer = (result.get("answer") or "").strip()
            sources = result.get("sources") or []
        except Exception:
            logger.exception("Local RAG chat failed unexpectedly")
            yield ("error", _GENERIC_CHAT_ERROR)
            return
        if not answer:
            answer = _GENERIC_CHAT_ERROR
        yield ("token", answer)
        yield ("done", {"answer": answer, "sources": sources})
        return

    # Groq chat path: retrieve once with the same scoping/filter/top-K,
    # build the same grounded prompt, then stream the model's tokens.
    try:
        retriever = _build_retriever(user_id, document_id)
        source_docs = retriever.invoke(question)
    except (EmbeddingServiceError, VectorStoreError) as exc:
        logger.error("AI chat streaming retrieval failed: %s", exc)
        yield ("error", _RETRIEVAL_ERROR_ANSWER)
        return
    except Exception:
        logger.exception("Document retrieval failed during streaming AI chat")
        yield ("error", _RETRIEVAL_ERROR_ANSWER)
        return

    sources = _sources_from_source_documents(source_docs, user_id)
    if not sources:
        # Same no-context safeguard as answer_question(): never generate or
        # stream an answer when no supporting document content was found.
        yield ("token", _NO_CONTEXT_ANSWER)
        yield ("done", {"answer": _NO_CONTEXT_ANSWER, "sources": []})
        return

    context = _context_from_documents(source_docs)
    groq_prompt = _build_rag_prompt(context, question)
    answer_parts = []
    try:
        for token in groq_service.stream_chat(groq_prompt):
            if not token:
                continue
            answer_parts.append(token)
            yield ("token", token)
    except groq_service.GroqServiceError as exc:
        logger.warning("Groq chat streaming failed: %s", exc)
        yield ("error", str(exc))
        return
    except Exception:
        logger.exception("Unexpected error while streaming Groq chat answer")
        yield ("error", _GENERIC_CHAT_ERROR)
        return

    answer = "".join(answer_parts).strip()
    if not answer:
        yield ("error", "The AI returned no content. Please try again.")
        return

    yield ("done", {"answer": answer, "sources": sources})


# ==========================================================================
# Document Analysis
# ==========================================================================

ANALYSIS_PROMPT_TEMPLATE = """You are a legal document analysis assistant. Analyze the
following legal document text and return your findings as a single valid JSON object
and NOTHING else — no markdown, no code fences, no commentary before or after.

The JSON object must have exactly these keys:

"summary": A concise, plain-English explanation of the document (3-6 sentences),
avoiding legal jargon where possible, understandable by a non-lawyer.

"important_dates": An object with these keys, each a string. If a date is not
present in the document, use the exact string "Not Found":
  "agreement_date", "effective_date", "expiry_date", "renewal_date",
  "payment_deadlines", "court_dates"

"people_mentioned": A list of objects, each with "name" and "role" (e.g. "Plaintiff",
"Defendant", "Landlord", "Tenant", "Company", "Government Authority"). Include
individuals, organizations, government authorities, and companies. If none are
found, return an empty list.

"actions_required": A list of strings describing obligations found in the document
(payments, signatures, renewals, filing deadlines, notices, compliance requirements).
If none are found, return an empty list.

"important_clauses": A list of objects, each with "clause_name" and "explanation"
(a brief plain-English explanation of that clause as it appears in this document).
Look for: Termination, Confidentiality, Payment, Liability, Arbitration,
Jurisdiction, Penalties, Force Majeure. If none of these clauses are found, return
an empty list.

"risk_flags": A list of objects, each with "aspect", "severity" and "explanation".
  Look for potentially concerning or risky language in the document, such as
  unbalanced obligations, broad liability, unilateral termination rights,
  missing safeguards, or unclear terms. "severity" must be one of: "low",
  "medium", or "high". "explanation" must be a short plain-English note on why
  the item may be a concern, and must clearly be framed as a risk flag for the
  user to review — NOT as a legal conclusion that the document is invalid,
  unenforceable or legally problematic.
  If no risk flags are identified, return an empty list.

"suggested_questions": A list of 3 to 6 practical questions the user may wish
  to discuss with a qualified lawyer, tailored to the document content. If none
  can be suggested, return an empty list.

"disclaimer": A short AI-generated disclaimer stating that this analysis is
  informational only and is not legal advice.

Document Text:
{document_text}

Respond with ONLY the JSON object described above."""

# Lightweight prompt for "summary" mode: only the two fields useful for a
# quick at-a-glance view. Skips people/actions/clauses extraction entirely,
# which noticeably reduces LLM generation time compared to full mode.
SUMMARY_PROMPT_TEMPLATE = """You are a legal document analysis assistant. Read the
following legal document text and return your findings as a single valid JSON object
and NOTHING else — no markdown, no code fences, no commentary before or after.

The JSON object must have exactly these keys:

"summary": A concise, plain-English explanation of the document (3-6 sentences),
avoiding legal jargon where possible, understandable by a non-lawyer.

"important_dates": An object with these keys, each a string. If a date is not
present in the document, use the exact string "Not Found":
  "agreement_date", "effective_date", "expiry_date", "renewal_date",
  "payment_deadlines", "court_dates"

Document Text:
{document_text}

Respond with ONLY the JSON object described above."""

# Valid values for the `mode` parameter of analyze_document().
ANALYSIS_MODES = {"summary", "full"}

# Maximum characters of document text sent to # Maximum characters of document text sent to the LLM in one analysis request.
# Keeps the prompt at a reasonable size/cost even though the model's context
# window is large enough to fit far more.
ANALYSIS_MAX_CHARS = 12000

_EMPTY_ANALYSIS = {
    "summary": "Analysis could not be generated for this document.",
    "important_dates": {
        "agreement_date": "Not Found",
        "effective_date": "Not Found",
        "expiry_date": "Not Found",
        "renewal_date": "Not Found",
        "payment_deadlines": "Not Found",
        "court_dates": "Not Found",
    },
    "people_mentioned": [],
    "actions_required": [],
    "important_clauses": [],
    "risk_flags": [],
    "suggested_questions": [],
    "disclaimer": (
        "This analysis is generated by an AI assistant from the document "
        "text and is provided for general information only. It is not "
        "legal advice. Please consult a qualified lawyer for advice on "
        "your specific situation."
    ),
}

# Reduced fallback used for "summary" mode, which only ever returns these
# two keys — no people/actions/clauses fields are included at all, so the
# frontend can tell the two modes apart by which keys are present.
_EMPTY_SUMMARY = {
    "summary": "Summary could not be generated for this document.",
    "important_dates": dict(_EMPTY_ANALYSIS["important_dates"]),
}


def _get_all_document_text(document_id, user_id):
    """
    Retrieve and reassemble the full text of a document from its indexed
    chunks in ChromaDB, ordered by chunk_index.

    Unlike answer_question(), this does not run a similarity search — it
    fetches every chunk belonging to the document directly by metadata,
    since document analysis needs the whole document, not top-k matches.

    Returns:
        str: The reassembled document text, or "" if no chunks are found.
    """
    vectorstore = get_vectorstore()

    results = vectorstore._collection.get(
        where={
            "$and": [
                {"document_id": str(document_id)},
                {"user_id": str(user_id)},
            ]
        }
    )

    documents = results.get("documents") or []
    metadatas = results.get("metadatas") or []

    if not documents:
        return ""

    # Re-order by chunk_index so the reassembled text reads in the
    # original document order, not ChromaDB's internal storage order.
    paired = sorted(
        zip(documents, metadatas),
        key=lambda item: item[1].get("chunk_index", 0),
    )
    return "\n".join(text for text, _ in paired)


def _parse_analysis_json(raw_text, empty_fallback=None):
    """
    Safely parse the LLM's analysis response into a dict.

    Strips markdown code fences if present, and falls back to the given
    empty structure if the response is not valid JSON.

    Args:
        raw_text (str): The raw LLM response.
        empty_fallback (dict, optional): Structure to fall back to and to
            fill in missing keys from. Defaults to the full analysis shape.
    """
    fallback = empty_fallback if empty_fallback is not None else _EMPTY_ANALYSIS
    cleaned = raw_text.strip()

    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()

    try:
        parsed = json.loads(cleaned)
    except (json.JSONDecodeError, ValueError):
        logger.exception("Failed to parse analysis JSON from LLM response")
        return dict(fallback)

    # Ensure all expected keys for this mode exist even if the model
    # omitted one — but only the keys relevant to this mode, so summary
    # mode responses never gain unrelated full-mode keys.
    for key, default_value in fallback.items():
        if key not in parsed:
            parsed[key] = default_value

    return parsed


def analyze_document(document_id, user_id, mode="full"):
    """
    Run a structured legal analysis of a document using the configured
    Ollama LLM, reusing the same indexed chunks from the RAG pipeline.

    Args:
        document_id (int): ID of the document to analyze.
        user_id (int): ID of the requesting user (for access scoping).
        mode (str): "full" (default) returns all 5 sections: summary,
            important_dates, people_mentioned, actions_required,
            important_clauses. "summary" returns only summary and
            important_dates, and skips the heavier extraction work,
            making it faster for a quick at-a-glance view.

    Returns:
        dict: Structured analysis. Keys present depend on `mode`.

    Raises:
        ValueError: If no indexed content is found for the document, or
            if `mode` is not a recognized value.
    """
    if mode not in ANALYSIS_MODES:
        raise ValueError(f"Unsupported analysis mode: {mode}")

    full_text = _get_all_document_text(document_id, user_id)

    if not full_text:
        raise ValueError("No indexed content found for this document.")

    was_truncated = len(full_text) > ANALYSIS_MAX_CHARS
    if was_truncated:
        full_text = full_text[:ANALYSIS_MAX_CHARS]

    if mode == "summary":
        prompt_template = SUMMARY_PROMPT_TEMPLATE
        empty_fallback = _EMPTY_SUMMARY
    else:
        prompt_template = ANALYSIS_PROMPT_TEMPLATE
        empty_fallback = _EMPTY_ANALYSIS

    prompt = prompt_template.format(document_text=full_text)

    def build_call(llm):
        return _llm_text(llm.invoke(prompt))

    raw_response, error_message = _call_llm_with_resilience(
        build_call, num_predict=Config.OLLAMA_JSON_NUM_PREDICT
    )
    if error_message:
        logger.error(
            "LLM call failed during document analysis (mode=%s): %s",
            mode,
            error_message,
        )
        # Raise rather than returning the empty-fallback dict: this is a
        # transient failure (quota/network/model outage), not "the
        # document couldn't be analyzed" — the caller (chat.py) must NOT
        # cache this as if it were a real analysis result, or the user
        # would keep seeing a stale "quota exceeded" message long after
        # the underlying issue is resolved.
        raise OllamaServiceError(error_message)

    result = _parse_analysis_json(raw_response, empty_fallback=empty_fallback)
    result["mode"] = mode
    result["truncated"] = was_truncated
    return result


# ==========================================================================
# Indian Language Translation
# ==========================================================================
# Uses the same Ollama LLM integration as analysis/chat — no separate
# translation API and no new dependency. Translation is a post-processing
# step applied to an already-generated English analysis, so it works with
# both "full" and "summary" mode results unchanged.

SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "bn": "Bengali",
    "mr": "Marathi",
    "gu": "Gujarati",
    "ml": "Malayalam",
    "pa": "Punjabi",
    "ur": "Urdu",
}

SINGLE_FIELD_TRANSLATE_PROMPT_TEMPLATE = """You are a professional legal translator. Translate the following text
accurately into fluent, natural {language_name}. Preserve the original meaning exactly —
do not add, remove, or invent any information.
Respond with ONLY the translated text — no quotes, no explanation, no notes,
no original text, nothing else.

Text: {text}

Translation:"""


# Set when a translation call fails, so the caller does not cache the
# untranslated English fallback as a finished translation.
_translation_failed = contextvars.ContextVar("translation_failed", default=False)


def translation_failed():
    """True if the last translate_analysis() left any text untranslated."""
    return _translation_failed.get()


def translate_text(text, language_name):
    if not text or not text.strip():
        return text

    prompt = SINGLE_FIELD_TRANSLATE_PROMPT_TEMPLATE.format(
        language_name=language_name,
        text=text,
    )

    def build_call(llm):
        return _llm_text(llm.invoke(prompt))

    raw_response, error_message = _call_llm_with_resilience(
        build_call, is_translation=True, num_predict=Config.OLLAMA_JSON_NUM_PREDICT
    )

    if error_message:
        logger.error("Translation to %s failed: %s", language_name, error_message)
        _translation_failed.set(True)
        return text

    cleaned = raw_response.strip()

    if len(cleaned) > 1 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
        cleaned = cleaned[1:-1].strip()

    return cleaned if cleaned else text

BATCH_TRANSLATE_PROMPT_TEMPLATE = """You are a professional legal translator. Translate each numbered line below
accurately into fluent, natural {language_name}. Preserve the original meaning exactly for
each line — do not add, remove, or invent any information.
Return the same numbering, one translated line per number, in the same order.
Do not merge, skip, add, or reorder lines. Do not add any commentary.

{numbered_items}

Translation:"""


def translate_list(items, language_name):
    """
    Translate a list of short strings in a single LLM call instead of one
    call per item. This is what makes translating a full-mode analysis
    (which can have many people/actions/clauses) fast — a document with
    10 items now costs 1 call here instead of 10 calls to translate_text().

    Falls back to per-item translate_text() calls if the batched response
    can't be reliably parsed back into the original number of items, and
    falls back further to the original text for any item that still can't
    be matched — so a batching hiccup never loses or corrupts an item.

    Args:
        items (list[str]): Strings to translate, in order.
        language_name (str): Human-readable target language, e.g. "Hindi".

    Returns:
        list[str]: Translated strings, same length and order as `items`.
    """
    non_empty_indices = [i for i, item in enumerate(items) if item and item.strip()]
    if not non_empty_indices:
        return list(items)

    numbered_items = "\n".join(f"{i + 1}. {items[i]}" for i in non_empty_indices)
    prompt = BATCH_TRANSLATE_PROMPT_TEMPLATE.format(
        language_name=language_name, numbered_items=numbered_items
    )

    def build_call(llm):
        return _llm_text(llm.invoke(prompt))

    raw_response, error_message = _call_llm_with_resilience(
        build_call, is_translation=True, num_predict=Config.OLLAMA_JSON_NUM_PREDICT
    )
    if error_message:
        logger.error(
            "Batch translation to %s failed (%s); falling back to per-item translation",
            language_name,
            error_message,
        )
        return [translate_text(item, language_name) for item in items]

    parsed = {}
    for line in raw_response.strip().splitlines():
        line = line.strip()
        if not line or "." not in line:
            continue
        number_part, _, text_part = line.partition(".")
        number_part = number_part.strip()
        text_part = text_part.strip()
        if number_part.isdigit() and text_part:
            parsed[int(number_part)] = text_part

    result = list(items)
    for i in non_empty_indices:
        translated = parsed.get(i + 1)
        # Fall back to the original English item if this specific line
        # wasn't present or didn't parse — never drop or blank an item.
        result[i] = translated if translated else items[i]

    return result


def translate_analysis(analysis, target_language_code):
    """
    Translate an already-generated English analysis dict into the given
    Indian language, reusing the existing Ollama LLM.

    Each list field (people roles, actions, clause names, clause
    explanations, risk flag aspects/explanations, suggested questions)
    is translated in one batched call via translate_list() rather than
    one call per item, keeping translation fast even for a full-mode
    analysis with many items. A failure translating one field only
    affects that field — it never fails the whole analysis.

    Never translated: JSON keys, "mode", "truncated", "language",
    "Not Found", date values, people's names, company names, and risk
    severity tokens ("low"/"medium"/"high") — severity must stay a
    machine-readable value so the UI badge mapping works in every
    language.

    Args:
        analysis (dict): The English analysis result from analyze_document().
        target_language_code (str): A key from SUPPORTED_LANGUAGES, e.g. "hi".

    Returns:
        dict: The translated analysis. Only keys present in the input are
            included in the output — mode/summary-scoped shape is preserved
            so the frontend's key-presence checks keep working unchanged.
            If target_language_code is "en", the original analysis is
            returned unchanged (just tagged with "language": "en").

    Raises:
        ValueError: If target_language_code is not in SUPPORTED_LANGUAGES.
    """
    if target_language_code == "en":
        result = dict(analysis)
        result["language"] = "en"
        return result

    if target_language_code not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language code: {target_language_code}")

    _translation_failed.set(False)
    language_name = SUPPORTED_LANGUAGES[target_language_code]
    result = dict(analysis)

    if "summary" in result:
        result["summary"] = translate_text(result["summary"], language_name)

    # Date values are never translated (e.g. "Not Found" and raw dates
    # must stay exactly as generated), so important_dates is copied as-is.
    if "important_dates" in result:
        result["important_dates"] = dict(result["important_dates"])

    if "people_mentioned" in result:
        people = result["people_mentioned"]
        translated_roles = translate_list(
            [p.get("role", "") for p in people], language_name
        )
        result["people_mentioned"] = [
            {"name": p.get("name"), "role": translated_roles[i]}
            for i, p in enumerate(people)
        ]

    if "actions_required" in result:
        result["actions_required"] = translate_list(
            result["actions_required"], language_name
        )

    if "important_clauses" in result:
        clauses = result["important_clauses"]
        translated_names = translate_list(
            [c.get("clause_name", "") for c in clauses], language_name
        )
        translated_explanations = translate_list(
            [c.get("explanation", "") for c in clauses], language_name
        )
        result["important_clauses"] = [
            {"clause_name": translated_names[i], "explanation": translated_explanations[i]}
            for i in range(len(clauses))
        ]

    # Risk review flags: translate the human-readable aspect/explanation
    # but keep the severity token exactly as generated so the frontend's
    # severity -> badge mapping keeps working in every language.
    if "risk_flags" in result:
        flags = result["risk_flags"]
        translated_aspects = translate_list(
            [f.get("aspect", "") for f in flags], language_name
        )
        translated_explanations = translate_list(
            [f.get("explanation", "") for f in flags], language_name
        )
        result["risk_flags"] = [
            {
                "aspect": translated_aspects[i],
                "severity": f.get("severity", "low"),
                "explanation": translated_explanations[i],
            }
            for i, f in enumerate(flags)
        ]

    if "suggested_questions" in result:
        result["suggested_questions"] = translate_list(
            result["suggested_questions"], language_name
        )

    if "disclaimer" in result:
        result["disclaimer"] = translate_text(result["disclaimer"], language_name)

    result["mode"] = analysis.get("mode", "full")
    result["truncated"] = analysis.get("truncated", False)
    result["language"] = target_language_code
    return result
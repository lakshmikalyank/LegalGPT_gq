"""
config.py

Central configuration module for the LegalGPT application.

This module defines the Config class used by the Flask application
factory to configure the app, database, file uploads, mail server,
and RAG (Retrieval Augmented Generation) pipeline settings.

Usage:
    from config import Config
    app.config.from_object(Config)
"""

import os

from dotenv import load_dotenv

# Base directory of the project (the folder containing this file)
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# Keep downloaded ML models (embeddings, OCR) inside the project folder so
# models fetched during the Render *build* are still present at runtime.
MODEL_CACHE_DIR = os.environ.get(
    "MODEL_CACHE_DIR", os.path.join(BASE_DIR, "model_cache")
)
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", MODEL_CACHE_DIR)
os.environ.setdefault("HF_HOME", os.path.join(MODEL_CACHE_DIR, "hf"))

# Load variables from a .env file in the project root into the process
# environment, before Config reads any of them via os.environ.get().
# Existing OS-level environment variables always take precedence over
# .env values (override=False), which is dotenv's default behavior.
load_dotenv(os.path.join(BASE_DIR, ".env"))


class Config:
    """
    Application configuration class.

    All configuration values are defined as class attributes so that
    Flask can load them directly via `app.config.from_object(Config)`.

    In a production deployment, secret values (SECRET_KEY, mail
    credentials, etc.) should be supplied via environment variables
    instead of being hardcoded here.
    """

    # ------------------------------------------------------------------
    # Core Flask settings
    # ------------------------------------------------------------------

    # Secret key used for session signing, CSRF protection, etc.
    # In production, always set this via an environment variable.
    # On Render (the RENDER env var is set automatically) a missing key
    # is a hard error so the insecure dev default can never be used in
    # production. Locally, the dev default is still allowed.
    SECRET_KEY = os.environ.get("SECRET_KEY")
    if not SECRET_KEY:
        if os.environ.get("RENDER"):
            raise RuntimeError(
                "SECRET_KEY environment variable must be set in production."
            )
        SECRET_KEY = "dev-secret-key-change-this-in-production-2024"

    # ------------------------------------------------------------------
    # Database settings (SQLite via Flask-SQLAlchemy)
    # ------------------------------------------------------------------

    # Path to the SQLite database file

    _db_url = os.environ.get("DATABASE_URL") or (
        "sqlite:///" + os.path.join(BASE_DIR, "legalgpt.db")
    )
    if _db_url.startswith("postgres://"):
        _db_url = "postgresql://" + _db_url[len("postgres://"):]
    SQLALCHEMY_DATABASE_URI = _db_url
    # Recycle pooled connections so a managed Postgres doesn't hand out
    # stale ones (harmless for SQLite).
    SQLALCHEMY_ENGINE_OPTIONS = {"pool_pre_ping": True}

    # Insert the default advocate records (idempotently) on startup.
    SEED_ADVOCATES_ON_STARTUP = (
        os.environ.get("SEED_ADVOCATES_ON_STARTUP", "true").lower() == "true"
    )

    # Disable modification tracking to save resources; not needed
    # unless using Flask-SQLAlchemy event signals.
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # Print SQL statements to console when True (useful for debugging)
    SQLALCHEMY_ECHO = False

    # ------------------------------------------------------------------
    # File upload settings
    # ------------------------------------------------------------------

    # Directory where uploaded PDF/DOCX documents are stored. Overridable
    # via UPLOAD_FOLDER so a Render persistent disk (e.g. mounted at
    # /var/data) can be used in production without changing the code.
    UPLOAD_FOLDER = os.environ.get(
        "UPLOAD_FOLDER", os.path.join(BASE_DIR, "uploads")
    )

    # Directory where AI-generated PDF documents are stored
    GENERATED_FOLDER = os.environ.get(
        "GENERATED_FOLDER", os.path.join(BASE_DIR, "generated_docs")
    )

    # Maximum allowed upload size: 16 MB
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024

    # Allowed file extensions for document uploads
    ALLOWED_EXTENSIONS = {"pdf", "docx", "jpg", "jpeg", "png"}

    MODEL_CACHE_DIR = MODEL_CACHE_DIR

    # Image / scanned-PDF text recognition runs locally with EasyOCR.

    # Safeguards for OCR (images and scanned PDFs)
    OCR_MAX_PDF_PAGES = int(os.environ.get("OCR_MAX_PDF_PAGES", 5))
    OCR_MAX_IMAGE_PIXELS = 25_000_000  # reject absurdly large images
    OCR_MAX_IMAGE_SIDE = 2400  # downscale larger images before OCR
    # EasyOCR language groups, ";"-separated, each a ","-separated list.
    # Default keeps the original English+Hindi and English+Telugu readers.
    # Use e.g. OCR_LANGUAGE_GROUPS="en" to cut memory use on small instances.
    OCR_LANGUAGE_GROUPS = [
        [l.strip() for l in grp.split(",") if l.strip()]
        for grp in os.environ.get("OCR_LANGUAGE_GROUPS", "en,hi;en,te").split(";")
        if grp.strip()
    ]

    # ------------------------------------------------------------------
    # ChromaDB / Vector store settings
    # ------------------------------------------------------------------

    # Directory where the persistent Chroma vector database is stored.
    # Overridable via CHROMA_DB_DIR for the same persistent-disk reason
    # as UPLOAD_FOLDER/GENERATED_FOLDER above.
    CHROMA_DB_DIR = os.environ.get(
        "CHROMA_DB_DIR", os.path.join(BASE_DIR, "chroma_db")
    )

    # Name of the collection used to store document embeddings
    CHROMA_COLLECTION_NAME = "legalgpt_documents"

    # ------------------------------------------------------------------
    # Embedding model settings (SentenceTransformers)
    # ------------------------------------------------------------------
    # Default is small (~80MB) and safe for typical laptops,
    # but is English-optimized — retrieval quality for non-English
    # source documents (Hindi/Telugu/Tamil, etc.) is weaker with it.
    #
    # For better multilingual retrieval quality, you can override this
    # via the EMBEDDING_MODEL_NAME env var with a multilingual model,
    # e.g. "paraphrase-multilingual-MiniLM-L12-v2". Be aware that model
    # is roughly 5-6x larger (~470MB) and may not fit safely alongside
    # everything else on a 512MB instance — test carefully before
    # relying on it in production on the free tier.
    EMBEDDING_BACKEND = os.environ.get("EMBEDDING_BACKEND", "sentence-transformers").lower()
    EMBEDDING_MODEL_NAME = os.environ.get(
        "EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2"
    )

    # ------------------------------------------------------------------
    # Text chunking settings (for RAG pipeline)
    # ------------------------------------------------------------------

    CHUNK_SIZE = 600
    CHUNK_OVERLAP = 100

    # ------------------------------------------------------------------
    # Ollama / LLM settings
    # ------------------------------------------------------------------
    # All AI features (chat, RAG, document analysis, translation,
    # summarization) run on a local Ollama server (Qwen model).

    OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL_NAME = os.environ.get("OLLAMA_MODEL_NAME", "qwen2.5:3b")

    # Translation quality on small models (e.g. qwen2.5:1.5b) for
    # lower-resource Indian languages can be unreliable. This lets
    # translation use a different, typically larger model than the one
    # used for analysis/chat, without slowing those down. Defaults to
    # the same model as OLLAMA_MODEL_NAME if not explicitly set.
    OLLAMA_TRANSLATION_MODEL_NAME = os.environ.get(
        "OLLAMA_TRANSLATION_MODEL_NAME", OLLAMA_MODEL_NAME
    )

    # Max tokens generated per call (original project value: 256).
    # Suitable for short chat answers, but far too small for the
    # structured-JSON features below, which would get truncated
    # mid-generation and fail to parse.
    OLLAMA_NUM_PREDICT = int(os.environ.get("OLLAMA_NUM_PREDICT", 256))

    # Generation budget for calls that must return a complete, non-truncated
    # payload: structured-JSON features (document analysis, problem solver
    # plans, AI document drafts, comparison explanations) and long-form
    # translation. 256 tokens cuts these off mid-output on the 3B model,
    # so they use a dedicated, larger budget.
    OLLAMA_JSON_NUM_PREDICT = int(os.environ.get("OLLAMA_JSON_NUM_PREDICT", 1024))

    # The Problem Solver plan (laws + 4-7 steps with detail + checklist +
    # evidence + escalation) routinely needs 1500-2000 tokens. At 1024 the
    # JSON was cut off mid-object, could not be parsed, and the user got the
    # generic "could not be generated" fallback instead of a real plan.
    OLLAMA_PROBLEM_NUM_PREDICT = int(os.environ.get("OLLAMA_PROBLEM_NUM_PREDICT", 2048))

    # Context window passed to Ollama. The prompt (~800 tokens) plus a
    # 2048-token answer does not fit Ollama's historical 2048 default, so
    # the prompt/answer were silently truncated. Set 0 to leave Ollama's
    # own default untouched.
    OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", 4096))

    # Default generation budget for "Draft with AI". Full documents are
    # plain text (not JSON); 800 tokens produces a complete standard draft
    # while keeping CPU / low-VRAM generation responsive.
    OLLAMA_DRAFT_NUM_PREDICT = int(os.environ.get("OLLAMA_DRAFT_NUM_PREDICT", 800))

    # Explicit opt-in budget for longer drafts (the "Longer draft" option /
    # `extended: true` on the draft API). Keeps the previous 1600-token
    # ceiling available without slowing every default request down.
    OLLAMA_DRAFT_LONG_NUM_PREDICT = int(
        os.environ.get("OLLAMA_DRAFT_LONG_NUM_PREDICT", 1600)
    )

    # Keep the Ollama model loaded in memory between requests (30 minutes)
    # so the first request does not pay the model-load cost again.
    OLLAMA_KEEP_ALIVE = os.environ.get("OLLAMA_KEEP_ALIVE", "30m")

    # ------------------------------------------------------------------
    # Cloud provider (Groq) — optional for Problem Solver and AI Chat
    # ------------------------------------------------------------------
    # The Legal Problem Solver and AI Chat may optionally use Groq's cloud
    # API instead of the local Ollama/Qwen model. Both reuse the same
    # Groq credentials/model settings below. This is opt-in: document
    # analysis, drafting and translation always stay on local Ollama.
    #
    #   PROBLEM_SOLVER_PROVIDER: "ollama" (default, local) or "groq".
    #   CHAT_PROVIDER:           "ollama" (default, local) or "groq".
    #   GROQ_API_KEY:            secret key — keep it in .env, never commit.
    #   GROQ_MODEL:              a Groq chat model available to the account.
    #                            If empty, the first available model on the
    #                            account is auto-selected (preferring the
    #                            general-purpose llama-3.x family) and
    #                            cached for the process lifetime.
    #   GROQ_NUM_PREDICT:        max generation tokens (plan JSON needs a
    #                            full budget so it is not truncated — the
    #                            full plan is ~2500+ chars ≈ 700-1300
    #                            tokens, and max_tokens is only an upper
    #                            bound, so a generous default costs
    #                            nothing extra).
    #   GROQ_TIMEOUT_SECONDS:    request timeout for Groq API calls.
    # Global switch. "groq" sends EVERY AI feature (chat, analysis,
    # translation, drafting, comparison, problem solver) to Groq and no
    # Ollama server is needed; it takes precedence over the two
    # per-feature settings below. Defaults to "groq" on Render (the RENDER
    # env var is set automatically) and "ollama" everywhere else.
    AI_PROVIDER = (
        os.environ.get("AI_PROVIDER")
        or ("groq" if os.environ.get("RENDER") else "ollama")
    ).strip().lower()
    # Optional, gpt-oss models only: "low", "medium" or "high". Empty
    # leaves Groq's default (translation always uses "low").
    GROQ_REASONING_EFFORT = (
        os.environ.get("GROQ_REASONING_EFFORT", "").strip().lower()
    )
    PROBLEM_SOLVER_PROVIDER = (
        os.environ.get("PROBLEM_SOLVER_PROVIDER", "ollama").strip().lower()
    )
    CHAT_PROVIDER = os.environ.get("CHAT_PROVIDER", "ollama").strip().lower()
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
    GROQ_MODEL = os.environ.get("GROQ_MODEL", "").strip()
    GROQ_NUM_PREDICT = int(os.environ.get("GROQ_NUM_PREDICT", 4096))
    GROQ_TIMEOUT_SECONDS = int(os.environ.get("GROQ_TIMEOUT_SECONDS", 120))

    # Number of top-matching chunks to retrieve for each query
    RETRIEVER_TOP_K = 2

    # ------------------------------------------------------------------
    # Flask-Login settings
    # ------------------------------------------------------------------

    REMEMBER_COOKIE_DURATION_DAYS = 7

    # ------------------------------------------------------------------
    # Mail / SMTP settings (for emailing generated documents)
    # ------------------------------------------------------------------

    MAIL_SERVER = os.environ.get("MAIL_SERVER", "smtp.gmail.com")
    MAIL_PORT = int(os.environ.get("MAIL_PORT", 587))
    MAIL_USE_TLS = True
    MAIL_USERNAME = os.environ.get("MAIL_USERNAME", "your-email@gmail.com")
    MAIL_PASSWORD = os.environ.get("MAIL_PASSWORD", "your-app-password")
    MAIL_DEFAULT_SENDER = os.environ.get(
        "MAIL_DEFAULT_SENDER", MAIL_USERNAME
    )
    
    # Public base URL used in password-reset emails. Render sets
    # RENDER_EXTERNAL_URL automatically; set APP_BASE_URL for a custom
    # domain. Never derived from the request's Host header.
    APP_BASE_URL = (
        os.environ.get("APP_BASE_URL")
        or os.environ.get("RENDER_EXTERNAL_URL")
        or "http://127.0.0.1:5000"
    ).rstrip("/")

    # Password reset links expire after 30 minutes
    PASSWORD_RESET_TOKEN_MAX_AGE = 1800


    # ------------------------------------------------------------------
    # Pagination settings
    # ------------------------------------------------------------------

    DOCUMENTS_PER_PAGE = 10
    ADVOCATES_PER_PAGE = 10
    CHAT_HISTORY_PER_PAGE = 20

    # ------------------------------------------------------------------
    # Admin settings
    # ------------------------------------------------------------------

    ADMIN_EMAIL = os.environ.get("ADMIN_EMAIL", "admin@legalgpt.com")

    @classmethod
    def init_app(cls, app):
        """
        Perform any additional initialization that requires the app
        instance (e.g., creating required directories).

        Args:
            app: The Flask application instance.
        """
        os.makedirs(cls.UPLOAD_FOLDER, exist_ok=True)
        os.makedirs(cls.GENERATED_FOLDER, exist_ok=True)
        os.makedirs(cls.CHROMA_DB_DIR, exist_ok=True)
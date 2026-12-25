# LegalGPT on Render with Groq

## What changed
| File | Change |
|---|---|
| `config.py` | Added `AI_PROVIDER` (defaults to `groq` on Render, `ollama` elsewhere), `GROQ_REASONING_EFFORT`, `APP_BASE_URL` |
| `app/services/groq_service.py` | Global switch; shared `invoke`/`stream` adapter on the existing client; model auto-select prefers `openai/gpt-oss-120b`; message for HTTP 413; no "use Ollama" hint in global mode |
| `app/services/rag_service.py` | `_build_llm` returns the Groq adapter in global mode; Groq errors pass through; records translation failures |
| `app/routes/chat.py` | A partly failed translation is no longer cached |
| `app/routes/auth.py` | Reset link uses `APP_BASE_URL` instead of hardcoded `127.0.0.1:5000` |
| `app/__init__.py` | Passes `cloud_ai` flag to templates |
| `index.html`, `problem.html` | Privacy wording matches the provider (no "local" claim under Groq) |
| `requirements.txt` | Added `gunicorn==23.0.0`; updated a comment |
| `.env.example` | Documented new variables |
| New | `render.yaml`, `.python-version`, `tests/test_ai_provider.py`, this file |

Prompts, routes, database schema, RAG retrieval, CSS and JavaScript are unchanged.
Problem Solver logic is unchanged.

## AI features on Groq
AI Chat, Problem Solver, Document Analysis (summary and full), translation,
Draft with AI (streaming and blocking), and the comparison explanation.
Template-based Generate Document and the text diff use no AI.
Ollama is **not** required when `AI_PROVIDER=groq`. It stays available locally.

## Model
`GROQ_MODEL=openai/gpt-oss-120b` (131k context, streaming). Third-party sources
report that Llama 3.3 70B left Groq's free/developer plans in August 2026, so
replace it if your local `.env` still names it. Check your console's model list.

**Free-plan limits** (reported for this model; confirm in your console): 30
requests/min, 1,000/day, **8,000 tokens/min**, 200,000/day, shared by all users.
- Full analysis of a long document sends up to 12,000 characters plus a 4,096
  output allowance. This is close to the limit and may be rejected, especially
  for Hindi or Telugu text. Lower `GROQ_NUM_PREDICT` (may cut off long outputs)
  or use the paid Developer plan.
- Translating a full analysis makes many calls and may be slow or partly fail.
  Retrying later works; partial results are not cached.

## Deploy
1. Put the project in a **private** Git repository. Leave out `legalgpt.db`,
   `chroma_db/`, `uploads/`, `generated_docs/` and `.env`.
2. In Render choose New > Blueprint and select the repository (`render.yaml`).
3. Enter `GROQ_API_KEY`, `BREVO_API_KEY`, `MAIL_DEFAULT_SENDER` when asked.
4. After the first deploy, **register your own account immediately**: the first
   registered user becomes admin.

Build command:

    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt && python -c "from app.services import rag_service as r; from config import Config; r.get_embedding_function(); [r._get_ocr_reader(l) for l in Config.OCR_LANGUAGE_GROUPS]"

Start command:

    gunicorn run:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 300

## Environment variables
| Variable | Value |
|---|---|
| `SECRET_KEY` | required, long random string (Blueprint generates it) |
| `ADMIN_SECRET_KEY` | needed for `/admin/register` |
| `AI_PROVIDER` | `groq` |
| `GROQ_API_KEY` | your key (secret) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` |
| `DATABASE_URL` | `sqlite:////var/data/legalgpt.db` |
| `UPLOAD_FOLDER` | `/var/data/uploads` |
| `GENERATED_FOLDER` | `/var/data/generated_docs` |
| `CHROMA_DB_DIR` | `/var/data/chroma_db` |
| `BREVO_API_KEY`, `MAIL_DEFAULT_SENDER` | for email (verified sender) |
| `APP_BASE_URL` | only for a custom domain |
| Optional | `GROQ_NUM_PREDICT`, `GROQ_TIMEOUT_SECONDS`, `GROQ_REASONING_EFFORT`, `OCR_LANGUAGE_GROUPS` |

## Storage and paid services
- A **persistent disk is required** for the database, uploads, generated files
  and ChromaDB. It needs a paid instance. Without it, data is lost on restart.
- The `standard` (2 GB) plan is a recommendation; memory use was not measured.
- A disk limits the service to one instance and causes brief downtime on deploy.
- To move local data, copy database, uploads, generated files and Chroma
  **together**. Your ZIP's database has no users or documents but its Chroma
  store has 8 leftover chunks, so start fresh on Render.

## Privacy
Under Groq, user questions, problem descriptions, drafting fields, retrieved or
full document text, and changed lines in comparisons are sent to Groq. This is
not a fully local or completely private deployment. Embeddings and OCR run on
your server.

## Testing
- Before changes: 144 passed. After: 153 passed (144 existing + 9 new).
- A local `gunicorn` run with CSRF on passed 24 checks, with a **fake Groq API**
  and **stub embeddings**. `gunicorn run:app` served `/`.
- **Not verified:** live Groq calls, answer quality, real embeddings or OCR, the
  PyTorch build step, real email delivery, and an actual Render deployment.

## Other limitations
- On Groq, standard and "longer" drafts share the same output ceiling.
- The comparison loading text still mentions a local model (`compare.js`).
- Existing, not changed: login redirects to any `next` URL (open redirect).
  Worth fixing before making the site public.

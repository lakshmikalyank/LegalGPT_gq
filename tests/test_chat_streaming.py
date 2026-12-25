"""
tests/test_chat_streaming.py

Targeted coverage for:
  * Groq AI Chat token streaming (groq_service.stream_chat + RAG pipeline)
  * /chat/ask/stream NDJSON contract, history persistence and error events
  * preserving /chat/ask JSON contract on unexpected failure
  * upload failure stages (extraction / embedding init / embedding
    generation / vector index), JSON error messages and cleanup
  * index_document partial-write cleanup and precomputed embeddings
  * embedding/vector-store caching and pinned model cache folder
  * CSRF JSON error shapes for chat/upload/document AJAX paths
"""

import io
import json
import os
import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app import db
from app.models import ChatHistory, Document, User
from app.services import groq_service, rag_service
from config import Config


@pytest.fixture(autouse=True)
def _reset_groq_state():
    groq_service.reset_cached_state()
    yield
    groq_service.reset_cached_state()


class _Chunk:
    """Mimics a Groq streaming chunk: chunk.choices[0].delta.content."""

    def __init__(self, content=None):
        delta = SimpleNamespace(content=content) if content is not None else None
        self.choices = [SimpleNamespace(delta=delta)] if delta else []


def _fake_groq_client(chunks=(), side_effect=None):
    fake = MagicMock()
    if side_effect is not None:
        fake.chat.completions.create.side_effect = side_effect
    else:
        fake.chat.completions.create.return_value = iter(list(chunks))
    return fake


def _enable_groq_chat(monkeypatch, api_key="k-test-chat"):
    monkeypatch.setattr("config.Config.CHAT_PROVIDER", "groq")
    monkeypatch.setattr("config.Config.GROQ_API_KEY", api_key)
    monkeypatch.setattr("config.Config.GROQ_MODEL", "test-groq-chat-model")


def _get_user_id(app, username="testuser"):
    with app.app_context():
        return User.query.filter_by(username=username).first().id


def _create_processed_document(app, user_id, filename="lease.pdf"):
    with app.app_context():
        document = Document(
            user_id=user_id,
            filename=filename,
            original_filename=filename,
            file_type="pdf",
            file_size=1024,
            chunk_count=1,
            processed=True,
        )
        db.session.add(document)
        db.session.commit()
        return document.id


def _ndjson_events(response):
    events = []
    for raw in response.get_data(as_text=True).splitlines():
        raw = raw.strip()
        if raw:
            events.append(json.loads(raw))
    return events


# ===========================================================================
# Groq chat streaming + RAG pipeline
# ===========================================================================

def test_stream_chat_streams_tokens_through_groq_client(monkeypatch):
    _enable_groq_chat(monkeypatch)
    fake = _fake_groq_client(
        chunks=[_Chunk("Hello"), _Chunk(None), _Chunk(" world"), _Chunk("")]
    )
    monkeypatch.setattr(groq_service, "_get_client", lambda: fake)

    tokens = list(groq_service.stream_chat("Grounded prompt"))

    assert tokens == ["Hello", " world"]
    kwargs = fake.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "test-groq-chat-model"
    assert kwargs["stream"] is True
    assert kwargs["messages"] == [{"role": "user", "content": "Grounded prompt"}]


def test_stream_chat_missing_key_reports_groq_config_without_ollama(monkeypatch):
    _enable_groq_chat(monkeypatch, api_key="")
    monkeypatch.setattr(
        rag_service, "Ollama",
        MagicMock(side_effect=AssertionError("Ollama must not be used")),
    )

    with pytest.raises(groq_service.GroqServiceError) as excinfo:
        list(groq_service.stream_chat("prompt"))

    assert "GROQ_API_KEY" in str(excinfo.value)


class _FakeRetriever:
    def __init__(self, docs):
        self.docs = docs
        self.invoke_calls = []

    def invoke(self, question):
        self.invoke_calls.append(question)
        return self.docs


class _FakeVectorStore:
    def __init__(self, retriever):
        self.retriever = retriever
        self.search_kwargs_calls = []

    def as_retriever(self, search_kwargs=None):
        self.search_kwargs_calls.append(search_kwargs)
        return self.retriever


def test_stream_answer_question_groq_retrieves_scoped_and_streams(
    auth_client, app, monkeypatch
):
    user_id = _get_user_id(app)
    doc_id = _create_processed_document(app, user_id, "lease.pdf")
    source_doc = SimpleNamespace(
        page_content="The lease ends on 31 December 2027.",
        metadata={
            "document_id": str(doc_id),
            "user_id": str(user_id),
            "chunk_index": 1,
        },
    )
    retriever = _FakeRetriever([source_doc])
    vectorstore = _FakeVectorStore(retriever)
    monkeypatch.setattr(rag_service, "get_vectorstore", lambda: vectorstore)
    monkeypatch.setattr(groq_service, "is_chat_enabled", lambda: True)
    captured_prompts = []

    def fake_stream(prompt):
        captured_prompts.append(prompt)
        yield "The lease "
        yield "ends in 2027."

    monkeypatch.setattr(groq_service, "stream_chat", fake_stream)
    monkeypatch.setattr(
        rag_service, "Ollama",
        MagicMock(side_effect=AssertionError("Ollama must not be used")),
    )

    with app.app_context():
        events = list(rag_service.stream_answer_question(
            "When does the lease end?", user_id, document_id=doc_id
        ))

    assert [kind for kind, _ in events] == ["token", "token", "done"]
    assert events[0][1] == "The lease "
    assert events[1][1] == "ends in 2027."
    done = events[-1][1]
    assert done["answer"] == "The lease ends in 2027."
    assert len(done["sources"]) == 1
    assert done["sources"][0]["filename"] == "lease.pdf"
    assert done["sources"][0]["chunk_index"] == 1

    # Same user/document where-filter and top-K as blocking RAG retrieval.
    assert vectorstore.search_kwargs_calls == [
        {
            "k": Config.RETRIEVER_TOP_K,
            "filter": {
                "$and": [
                    {"user_id": str(user_id)},
                    {"document_id": str(doc_id)},
                ]
            },
        }
    ]
    assert retriever.invoke_calls == ["When does the lease end?"]

    # Same grounded RAG prompt template/context/question as blocking chat.
    assert len(captured_prompts) == 1
    assert captured_prompts[0] == rag_service.RAG_PROMPT_TEMPLATE.format(
        context="The lease ends on 31 December 2027.",
        question="When does the lease end?",
    )


def test_stream_answer_question_no_sources_returns_guard_without_groq(
    monkeypatch
):
    retriever = _FakeRetriever([])
    vectorstore = _FakeVectorStore(retriever)
    monkeypatch.setattr(rag_service, "get_vectorstore", lambda: vectorstore)
    monkeypatch.setattr(groq_service, "is_chat_enabled", lambda: True)
    stream_mock = MagicMock(side_effect=AssertionError("Groq must not be called"))
    monkeypatch.setattr(groq_service, "stream_chat", stream_mock)

    events = list(rag_service.stream_answer_question("Unknown?", 1))

    assert [kind for kind, _ in events] == ["token", "done"]
    assert "could not find any relevant content" in events[0][1].lower()
    assert events[-1][1]["sources"] == []
    stream_mock.assert_not_called()
    assert vectorstore.search_kwargs_calls[0]["filter"] == {"user_id": "1"}


def test_stream_answer_question_groq_failure_emits_error_event(monkeypatch):
    source_doc = SimpleNamespace(
        page_content="Lease text.",
        metadata={"document_id": "1", "user_id": "1", "chunk_index": 0},
    )
    monkeypatch.setattr(
        rag_service, "get_vectorstore",
        lambda: _FakeVectorStore(_FakeRetriever([source_doc])),
    )
    monkeypatch.setattr(groq_service, "is_chat_enabled", lambda: True)

    def failing_stream(prompt):
        yield "Partial "
        raise groq_service.GroqServiceError(
            "Groq rejected the API key (authentication failed)."
        )

    monkeypatch.setattr(groq_service, "stream_chat", failing_stream)

    events = list(rag_service.stream_answer_question("question", 1))

    assert [kind for kind, _ in events] == ["token", "error"]
    assert events[-1][1] == "Groq rejected the API key (authentication failed)."
    assert "Traceback" not in events[-1][1]


def test_stream_answer_question_local_provider_reuses_blocking_answer(
    monkeypatch
):
    monkeypatch.setattr(groq_service, "is_chat_enabled", lambda: False)
    mock_answer = MagicMock(return_value={
        "answer": "Local Ollama answer.",
        "sources": [{"document_id": 1, "chunk_index": 0, "text": "x"}],
    })
    monkeypatch.setattr(rag_service, "answer_question", mock_answer)
    monkeypatch.setattr(
        groq_service, "stream_chat",
        MagicMock(side_effect=AssertionError("Groq must not be called")),
    )

    events = list(rag_service.stream_answer_question(
        "question", user_id=7, document_id=3
    ))

    assert events[0] == ("token", "Local Ollama answer.")
    assert events[1][0] == "done"
    assert events[1][1]["answer"] == "Local Ollama answer."
    assert events[1][1]["sources"][0]["text"] == "x"
    mock_answer.assert_called_once_with(
        question="question", user_id=7, document_id=3
    )


@pytest.mark.parametrize(
    "exc",
    [
        rag_service.EmbeddingServiceError("embedding model could not load"),
        rag_service.VectorStoreError("vector store could not open"),
        RuntimeError("unexpected retrieval failure"),
    ],
)
def test_answer_question_returns_friendly_answer_on_retrieval_errors(
    monkeypatch, exc
):
    monkeypatch.setattr(rag_service, "get_vectorstore", MagicMock(side_effect=exc))

    result = rag_service.answer_question("question", 1)

    assert "could not retrieve relevant content" in result["answer"].lower()
    assert result["sources"] == []


# ===========================================================================
# /chat/ask/stream route
# ===========================================================================

def test_chat_stream_route_emits_ndjson_and_saves_history(
    auth_client, app, monkeypatch
):
    user_id = _get_user_id(app)
    doc_id = _create_processed_document(app, user_id)
    captured = {}

    def fake_stream(question, user_id, document_id=None):
        captured.update(
            question=question, user_id=user_id, document_id=document_id
        )
        yield ("token", "Rent ")
        yield ("token", "is Rs. 10,000.")
        yield ("done", {
            "answer": "Rent is Rs. 10,000.",
            "sources": [{
                "document_id": doc_id,
                "chunk_index": 0,
                "text": "Rent is Rs. 10,000 per month.",
                "filename": "lease.pdf",
            }],
        })

    monkeypatch.setattr(
        rag_service, "stream_answer_question", fake_stream
    )

    response = auth_client.post(
        "/chat/ask/stream",
        json={"question": "What is the rent?", "document_id": doc_id},
    )

    assert response.status_code == 200
    assert response.mimetype == "application/x-ndjson"
    assert response.headers["Cache-Control"] == "no-cache"
    assert response.headers["X-Accel-Buffering"] == "no"

    events = _ndjson_events(response)
    assert [e["event"] for e in events] == ["start", "token", "token", "done"]
    assert events[1]["data"] == "Rent "
    assert events[2]["data"] == "is Rs. 10,000."
    done = events[-1]
    assert done["answer"] == "Rent is Rs. 10,000."
    assert done["sources"][0]["filename"] == "lease.pdf"
    assert done["timestamp"]

    assert captured == {
        "question": "What is the rent?",
        "user_id": user_id,
        "document_id": doc_id,
    }
    with app.app_context():
        rows = ChatHistory.query.filter_by(user_id=user_id).all()
        assert len(rows) == 1
        assert rows[0].question == "What is the rent?"
        assert rows[0].answer == "Rent is Rs. 10,000."
        assert rows[0].document_id == doc_id


def test_chat_stream_route_error_event_does_not_save_history(
    auth_client, app, monkeypatch
):
    user_id = _get_user_id(app)

    def fake_stream(question, user_id, document_id=None):
        yield ("token", "partial")
        yield ("error", "Groq rejected the API key (authentication failed).")

    monkeypatch.setattr(rag_service, "stream_answer_question", fake_stream)

    response = auth_client.post(
        "/chat/ask/stream", json={"question": "Question?", "document_id": None}
    )

    assert response.status_code == 200
    events = _ndjson_events(response)
    assert [e["event"] for e in events] == ["start", "token", "error"]
    assert events[-1]["message"] == "Groq rejected the API key (authentication failed)."
    with app.app_context():
        assert ChatHistory.query.filter_by(user_id=user_id).count() == 0


def test_chat_stream_route_unexpected_error_is_error_event_not_500(
    auth_client, app, monkeypatch
):
    user_id = _get_user_id(app)

    def exploding_stream(question, user_id, document_id=None):
        yield ("token", "partial")
        raise RuntimeError("boom")

    monkeypatch.setattr(
        rag_service, "stream_answer_question", exploding_stream
    )

    response = auth_client.post(
        "/chat/ask/stream", json={"question": "Question?", "document_id": None}
    )

    assert response.status_code == 200
    events = _ndjson_events(response)
    assert events[-1]["event"] == "error"
    assert "please try again" in events[-1]["message"].lower()
    with app.app_context():
        assert ChatHistory.query.filter_by(user_id=user_id).count() == 0


def test_chat_stream_route_validates_question_and_document(
    auth_client, app
):
    empty = auth_client.post(
        "/chat/ask/stream", json={"question": "   ", "document_id": None}
    )
    assert empty.status_code == 400
    assert empty.get_json()["success"] is False

    forbidden = auth_client.post(
        "/chat/ask/stream", json={"question": "Hi?", "document_id": 99999}
    )
    assert forbidden.status_code == 403
    assert forbidden.get_json()["success"] is False
    assert forbidden.get_json()["message"] == "Invalid document."


def test_blocking_chat_ask_unexpected_error_returns_json_not_html(
    auth_client, monkeypatch
):
    monkeypatch.setattr(
        rag_service, "answer_question",
        MagicMock(side_effect=RuntimeError("boom")),
    )
    response = auth_client.post(
        "/chat/ask", json={"question": "Question?", "document_id": None}
    )
    assert response.status_code == 500
    payload = response.get_json()
    assert payload["success"] is False
    assert "could not answer" in payload["message"].lower()


# ===========================================================================
# Upload failure stages + cleanup
# ===========================================================================

def _upload_pdf(client, filename="broken.pdf"):
    return client.post(
        "/upload",
        data={"file": (io.BytesIO(b"%PDF-1.4 fake document content"), filename)},
        content_type="multipart/form-data",
    )


def test_upload_extraction_error_returns_400_and_cleans_up(
    auth_client, app, monkeypatch
):
    monkeypatch.setattr(
        rag_service, "extract_text",
        MagicMock(side_effect=rag_service.DocumentExtractionError(
            "No readable text was found in this PDF."
        )),
    )
    index_mock = MagicMock()
    delete_mock = MagicMock()
    monkeypatch.setattr(rag_service, "index_document", index_mock)
    monkeypatch.setattr(rag_service, "delete_document_embeddings", delete_mock)

    response = _upload_pdf(auth_client, "none.pdf")

    assert response.status_code == 400
    payload = response.get_json()
    assert payload["success"] is False
    assert payload["message"] == "No readable text was found in this PDF."
    index_mock.assert_not_called()
    delete_mock.assert_not_called()
    with app.app_context():
        assert Document.query.filter_by(original_filename="none.pdf").count() == 0
    assert os.listdir(app.config["UPLOAD_FOLDER"]) == []


def test_upload_unexpected_extraction_error_returns_json_500_and_cleans_up(
    auth_client, app, monkeypatch
):
    monkeypatch.setattr(
        rag_service, "extract_text",
        MagicMock(side_effect=RuntimeError("extractor exploded")),
    )
    monkeypatch.setattr(
        rag_service, "index_document",
        MagicMock(side_effect=AssertionError("index_document must not run")),
    )

    response = _upload_pdf(auth_client, "boom.pdf")

    assert response.status_code == 500
    payload = response.get_json()
    assert payload["success"] is False
    assert "could not be read" in payload["message"].lower()
    with app.app_context():
        assert Document.query.filter_by(original_filename="boom.pdf").count() == 0
    assert os.listdir(app.config["UPLOAD_FOLDER"]) == []


@pytest.mark.parametrize(
    "exc, expected_status",
    [
        (
            rag_service.EmbeddingServiceError(
                "The document embedding model 'all-MiniLM-L6-v2' could not be loaded."
            ),
            503,
        ),
        (
            rag_service.EmbeddingGenerationError(
                "The document text could not be converted into searchable embeddings."
            ),
            500,
        ),
        (
            rag_service.VectorStoreError(
                "The document could not be added to the search index."
            ),
            500,
        ),
    ],
)
def test_upload_indexing_failures_are_distinguished_and_cleaned_up(
    auth_client, app, monkeypatch, exc, expected_status
):
    monkeypatch.setattr(rag_service, "extract_text", lambda path, ext: "Some valid text.")
    monkeypatch.setattr(
        rag_service, "index_document", MagicMock(side_effect=exc)
    )
    delete_mock = MagicMock()
    monkeypatch.setattr(rag_service, "delete_document_embeddings", delete_mock)

    response = _upload_pdf(auth_client, "lease.pdf")

    assert response.status_code == expected_status
    payload = response.get_json()
    assert payload["success"] is False
    assert payload["message"] == str(exc)
    assert delete_mock.call_count == 1
    with app.app_context():
        assert Document.query.filter_by(original_filename="lease.pdf").count() == 0
    assert os.listdir(app.config["UPLOAD_FOLDER"]) == []


def test_upload_unexpected_indexing_error_returns_json_500_and_cleans_up(
    auth_client, app, monkeypatch
):
    monkeypatch.setattr(rag_service, "extract_text", lambda path, ext: "Some valid text.")
    monkeypatch.setattr(
        rag_service, "index_document",
        MagicMock(side_effect=RuntimeError("unexpected index boom")),
    )
    delete_mock = MagicMock()
    monkeypatch.setattr(rag_service, "delete_document_embeddings", delete_mock)

    response = _upload_pdf(auth_client, "lease.pdf")

    assert response.status_code == 500
    payload = response.get_json()
    assert payload["success"] is False
    assert "search index" in payload["message"].lower()
    assert delete_mock.call_count == 1
    with app.app_context():
        assert Document.query.filter_by(original_filename="lease.pdf").count() == 0
    assert os.listdir(app.config["UPLOAD_FOLDER"]) == []


# ===========================================================================
# index_document: embeddings/upsert and partial-write cleanup
# ===========================================================================

class _FakeCollection:
    def __init__(self, fail_upsert_call=None, fail_delete=False):
        self.rows = {}
        self.upsert_calls = []
        self.delete_calls = []
        self.fail_upsert_call = fail_upsert_call
        self.fail_delete = fail_delete

    def upsert(self, ids, embeddings, metadatas, documents):
        call_no = len(self.upsert_calls) + 1
        self.upsert_calls.append({
            "ids": list(ids),
            "embeddings": list(embeddings),
            "metadatas": list(metadatas),
            "documents": list(documents),
        })
        for i, item_id in enumerate(ids):
            self.rows[item_id] = (
                embeddings[i], metadatas[i], documents[i]
            )
        if self.fail_upsert_call == call_no:
            raise RuntimeError("chroma upsert failed")

    def delete(self, ids=None, where=None):
        self.delete_calls.append({"ids": list(ids) if ids else ids, "where": where})
        if self.fail_delete:
            raise RuntimeError("chroma delete failed")
        for item_id in ids or []:
            self.rows.pop(item_id, None)


def _fake_vectorstore(collection):
    return SimpleNamespace(_collection=collection, persist=MagicMock())


def test_index_document_embeds_upfront_and_upserts_chunks(monkeypatch):
    collection = _FakeCollection()
    vectorstore = _fake_vectorstore(collection)
    embedding_fn = MagicMock()
    embedding_fn.embed_documents.return_value = [[1.0], [2.0], [3.0]]
    monkeypatch.setattr(rag_service, "chunk_text", lambda text: ["c0", "c1", "c2"])
    monkeypatch.setattr(rag_service, "get_vectorstore", lambda: vectorstore)
    monkeypatch.setattr(rag_service, "get_embedding_function", lambda: embedding_fn)

    count = rag_service.index_document(7, 3, "raw text")

    assert count == 3
    embedding_fn.embed_documents.assert_called_once_with(["c0", "c1", "c2"])
    assert len(collection.upsert_calls) == 1
    call = collection.upsert_calls[0]
    assert call["ids"] == ["doc7_chunk0", "doc7_chunk1", "doc7_chunk2"]
    assert call["embeddings"] == [[1.0], [2.0], [3.0]]
    assert call["metadatas"] == [
        {"document_id": "7", "user_id": "3", "chunk_index": 0},
        {"document_id": "7", "user_id": "3", "chunk_index": 1},
        {"document_id": "7", "user_id": "3", "chunk_index": 2},
    ]
    assert call["documents"] == ["c0", "c1", "c2"]
    vectorstore.persist.assert_called_once()


def test_index_document_embedding_failure_on_later_batch_cleans_up_partial(
    monkeypatch
):
    collection = _FakeCollection()
    vectorstore = _fake_vectorstore(collection)
    chunks = [f"chunk{i}" for i in range(17)]  # batch 16 + 1
    embedding_fn = MagicMock()
    embedding_fn.embed_documents.side_effect = [
        [[float(i)] for i in range(16)],
        RuntimeError("embedding model crashed"),
    ]
    monkeypatch.setattr(rag_service, "chunk_text", lambda text: chunks)
    monkeypatch.setattr(rag_service, "get_vectorstore", lambda: vectorstore)
    monkeypatch.setattr(rag_service, "get_embedding_function", lambda: embedding_fn)

    with pytest.raises(rag_service.EmbeddingGenerationError) as excinfo:
        rag_service.index_document(9, 1, "raw text")

    assert "could not be converted into searchable embeddings" in str(excinfo.value)
    # First batch had been written; it must be deleted again.
    assert len(collection.upsert_calls) == 1
    assert len(collection.upsert_calls[0]["ids"]) == 16
    assert collection.delete_calls == [
        {"ids": [f"doc9_chunk{i}" for i in range(16)], "where": None}
    ]
    assert collection.rows == {}
    vectorstore.persist.assert_called_once()  # cleanup persist


def test_index_document_vector_store_failure_cleans_up_all_attempted_chunks(
    monkeypatch
):
    collection = _FakeCollection(fail_upsert_call=2)
    vectorstore = _fake_vectorstore(collection)
    chunks = [f"chunk{i}" for i in range(17)]
    embedding_fn = MagicMock()
    embedding_fn.embed_documents.side_effect = [
        [[float(i)] for i in range(16)],
        [[16.0]],
    ]
    monkeypatch.setattr(rag_service, "chunk_text", lambda text: chunks)
    monkeypatch.setattr(rag_service, "get_vectorstore", lambda: vectorstore)
    monkeypatch.setattr(rag_service, "get_embedding_function", lambda: embedding_fn)

    with pytest.raises(rag_service.VectorStoreError) as excinfo:
        rag_service.index_document(9, 1, "raw text")

    assert "could not be added to the search index" in str(excinfo.value)
    assert collection.delete_calls == [
        {"ids": [f"doc9_chunk{i}" for i in range(17)], "where": None}
    ]
    assert collection.rows == {}


# ===========================================================================
# Cached embedding / vector-store instances and pinned model cache
# ===========================================================================

def test_get_embedding_function_pins_cache_and_is_reused(monkeypatch, tmp_path):
    cache_dir = str(tmp_path / "model_cache")
    monkeypatch.setattr("config.Config.EMBEDDING_BACKEND", "sentence-transformers")
    monkeypatch.setattr("config.Config.EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    monkeypatch.setattr("config.Config.MODEL_CACHE_DIR", cache_dir)
    monkeypatch.setattr(rag_service, "_embedding_function", None)

    created = []

    def fake_embedding_cls(**kwargs):
        instance = SimpleNamespace(kwargs=kwargs)
        created.append(instance)
        return instance

    monkeypatch.setattr(
        "langchain_community.embeddings.SentenceTransformerEmbeddings",
        fake_embedding_cls,
    )

    first = rag_service.get_embedding_function()
    second = rag_service.get_embedding_function()

    assert first is second
    assert len(created) == 1
    assert first.kwargs == {
        "model_name": "all-MiniLM-L6-v2",
        "cache_folder": cache_dir,
    }


def test_get_embedding_function_wraps_meta_tensor_init_failure(monkeypatch):
    monkeypatch.setattr(rag_service, "_embedding_function", None)
    monkeypatch.setattr(
        "langchain_community.embeddings.SentenceTransformerEmbeddings",
        MagicMock(side_effect=NotImplementedError(
            "Cannot copy out of meta tensor; no data!"
        )),
    )

    with pytest.raises(rag_service.EmbeddingServiceError) as excinfo:
        rag_service.get_embedding_function()

    message = str(excinfo.value)
    assert "embedding model" in message.lower()
    assert "could not be loaded" in message.lower()
    assert isinstance(excinfo.value.__cause__, NotImplementedError)
    assert rag_service._embedding_function is None  # retry remains possible


def test_get_vectorstore_is_cached(monkeypatch):
    monkeypatch.setattr(rag_service, "_vectorstore", None)
    embedding_fn = object()
    monkeypatch.setattr(rag_service, "get_embedding_function", lambda: embedding_fn)
    created = []

    def fake_chroma(**kwargs):
        instance = SimpleNamespace(kwargs=kwargs)
        created.append(instance)
        return instance

    monkeypatch.setattr(rag_service, "Chroma", fake_chroma)

    first = rag_service.get_vectorstore()
    second = rag_service.get_vectorstore()

    assert first is second
    assert len(created) == 1
    assert first.kwargs["embedding_function"] is embedding_fn


def test_get_vectorstore_wraps_init_failure(monkeypatch):
    monkeypatch.setattr(rag_service, "_vectorstore", None)
    monkeypatch.setattr(rag_service, "get_embedding_function", lambda: object())
    monkeypatch.setattr(
        rag_service, "Chroma", MagicMock(side_effect=RuntimeError("bad db path"))
    )

    with pytest.raises(rag_service.VectorStoreError) as excinfo:
        rag_service.get_vectorstore()

    assert "search index could not be opened" in str(excinfo.value).lower()
    assert rag_service._vectorstore is None


# ===========================================================================
# CSRF JSON error shapes on AJAX endpoints (admin stays HTML: test_csrf.py)
# ===========================================================================

@pytest.fixture
def csrf_chat_app(tmp_path, monkeypatch):
    from app import create_app

    class CsrfChatConfig(Config):
        TESTING = True
        SEED_ADVOCATES_ON_STARTUP = False
        WTF_CSRF_ENABLED = True
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{tmp_path / 'csrf-chat.db'}"
        UPLOAD_FOLDER = str(tmp_path / "uploads")
        GENERATED_FOLDER = str(tmp_path / "generated")
        CHROMA_DB_DIR = str(tmp_path / "chroma")

    monkeypatch.setattr(
        rag_service.Config, "CHROMA_DB_DIR", str(tmp_path / "chroma")
    )
    monkeypatch.setattr(rag_service, "_vectorstore", None)
    application = create_app(CsrfChatConfig)
    application.config["SERVER_NAME"] = "localhost"
    yield application


def _hidden_csrf_token(html_text):
    match = re.search(r'name="csrf_token"\s+value="([^"]+)"', html_text)
    assert match, "expected a hidden csrf_token input"
    return match.group(1)


def _register_and_login_csrf(client):
    token = _hidden_csrf_token(client.get("/register").get_data(as_text=True))
    client.post(
        "/register",
        data={
            "username": "csrfchat",
            "email": "csrfchat@example.com",
            "password": "password123",
            "confirm_password": "password123",
            "csrf_token": token,
        },
    )
    token = _hidden_csrf_token(client.get("/login").get_data(as_text=True))
    client.post(
        "/login",
        data={
            "username": "csrfchat",
            "password": "password123",
            "csrf_token": token,
        },
    )


def test_chat_stream_csrf_failure_returns_json_message(csrf_chat_app):
    client = csrf_chat_app.test_client()
    _register_and_login_csrf(client)

    response = client.post(
        "/chat/ask/stream", json={"question": "Hi?", "document_id": None}
    )

    assert response.status_code == 400
    payload = response.get_json()
    assert payload["success"] is False
    assert "refresh" in payload["message"].lower()


def test_upload_csrf_failure_returns_json_not_html(csrf_chat_app):
    client = csrf_chat_app.test_client()
    _register_and_login_csrf(client)

    response = _upload_pdf(client, "lease.pdf")

    assert response.status_code == 400
    assert response.is_json
    payload = response.get_json()
    assert payload["success"] is False
    assert "refresh" in payload["message"].lower()


def test_document_delete_csrf_failure_returns_json_not_html(csrf_chat_app):
    client = csrf_chat_app.test_client()
    _register_and_login_csrf(client)

    response = client.post("/documents/1/delete")

    assert response.status_code == 400
    assert response.is_json
    payload = response.get_json()
    assert payload["success"] is False
    assert "refresh" in payload["message"].lower()

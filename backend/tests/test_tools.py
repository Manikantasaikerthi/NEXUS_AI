"""Unit tests for document RAG store, web search formatting, and upload API."""

from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from nexus_tools.doc_store import DocumentStore
from nexus_tools.web_search import format_search_context, needs_web_search


def test_document_store_indexes_and_retrieves(tmp_path: Path) -> None:
    store = DocumentStore(upload_dir=tmp_path)
    info = store.add_file(
        "project_notes.txt",
        b"NEXUS-LLM uses an RTX 4060 GPU with 8 GB VRAM. The BPE tokenizer has 8000 tokens.",
    )
    assert info["chunks"] >= 1
    hits = store.search("What GPU does NEXUS-LLM use?")
    assert hits and "RTX 4060" in hits[0].text


def test_web_search_heuristic_and_untrusted_framing() -> None:
    assert needs_web_search("What are the recently released movies today?")
    ctx = format_search_context(
        [{"title": "Test", "body": "Sample snippet", "url": "https://example.com"}]
    )
    assert "LIVE WEB RESULTS" in ctx


def test_upload_and_docs_endpoints() -> None:
    client = TestClient(app)
    res = client.post(
        "/api/upload",
        files={"file": ("sample.txt", b"KL University CSE student building NEXUS-LLM.", "text/plain")},
    )
    assert res.status_code == 200
    assert "sample.txt" in res.json()["docs"]

    docs_res = client.get("/api/docs")
    assert docs_res.status_code == 200
    assert "sample.txt" in docs_res.json()["docs"]

    del_res = client.delete("/api/docs")
    assert del_res.status_code == 200

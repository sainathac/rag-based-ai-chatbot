import re

from fastapi.testclient import TestClient
from langchain_core.documents import Document

import backend

client = TestClient(backend.app)


def _patch_intent(monkeypatch, intent):
    monkeypatch.setattr(backend, "classify_intent", lambda question: intent)


def test_empty_question_is_400():
    r = client.post("/api/ask", json={"question": "   "})
    assert r.status_code == 400


def test_greeting_skips_retrieval(monkeypatch):
    _patch_intent(monkeypatch, "GREETING")
    monkeypatch.setattr(
        backend,
        "retrieve",
        lambda q: (_ for _ in ()).throw(AssertionError("retrieval must not run")),
    )
    r = client.post("/api/ask", json={"question": "hi"})
    assert r.status_code == 200
    body = r.json()
    assert body["sources"] == []
    assert body["answer"].startswith("Hey!")


def test_capability_reply(monkeypatch):
    _patch_intent(monkeypatch, "CAPABILITY")
    r = client.post("/api/ask", json={"question": "what would you do"})
    assert r.status_code == 200
    assert "data fed to me" in r.json()["answer"]


def test_out_of_scope_reply_uses_spec_wording(monkeypatch):
    _patch_intent(monkeypatch, "OUT_OF_SCOPE")
    r = client.post("/api/ask", json={"question": "write me a python script"})
    assert r.status_code == 200
    body = r.json()
    assert body["sources"] == []
    assert "queries cleared on the data fed to me" in body["answer"]


def test_datetime_is_formatted_clock(monkeypatch):
    _patch_intent(monkeypatch, "DATETIME")
    r = client.post("/api/ask", json={"question": "what's the time"})
    assert r.status_code == 200
    assert re.search(
        r"(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday), \w+ \d{2}, \d{4} — \d{2}:\d{2}",
        r.json()["answer"],
    )


def test_document_path_still_filters_and_generates(monkeypatch):
    _patch_intent(monkeypatch, "DOCUMENT")
    doc = Document(
        page_content="the rabbit-hole went straight on", metadata={"source": "alice.md"}
    )
    monkeypatch.setattr(backend, "retrieve", lambda q: [(doc, 0.50)])  # sim 0.50 >= 0.4

    monkeypatch.setattr(
        backend, "generate", lambda question, context: "Alice went down the hole."
    )
    r = client.post("/api/ask", json={"question": "where did Alice go?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Alice went down the hole."
    assert len(body["sources"]) == 1
    assert body["sources"][0]["score"] == 0.5  # displayed as similarity


def test_document_no_match_message(monkeypatch):
    _patch_intent(monkeypatch, "DOCUMENT")
    doc = Document(page_content="unrelated", metadata={"source": "alice.md"})
    monkeypatch.setattr(backend, "retrieve", lambda q: [(doc, 0.90)])  # sim 0.10 < 0.4
    r = client.post("/api/ask", json={"question": "anything"})
    assert r.status_code == 200
    assert r.json() == {
        "answer": "No matching results found.",
        "sources": [],
        "model": backend.LLM_MODEL,
    }


def test_classify_failure_is_502_not_silent_rag(monkeypatch):
    def fake_classify(question):
        raise RuntimeError("LLM gateway returned 503")

    monkeypatch.setattr(backend, "classify_intent", fake_classify)
    r = client.post("/api/ask", json={"question": "hi"})
    assert r.status_code == 502
    assert "503" in r.json()["detail"]

# Interactive Chatbot (Intent Routing + Playful UI) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Route messages through a five-intent LangGraph classifier before retrieval so greetings/capability/time/out-of-scope get instant replies while document questions keep the verified RAG path — with LangChain prompt templates + ChatAnthropic for both LLM calls, and a lighter playful UI.

**Architecture:** A `StateGraph` dispatches each message: a `classify` node (ChatPromptTemplate | ChatAnthropic against the LLM gateway) routes to a plain-Python `reply` node (templates/clock) or into the unchanged retrieve → `filter_hits` (0.4) → generate path, where `generate` also uses a ChatPromptTemplate | ChatAnthropic chain. Deterministic steps stay plain Python (user guidance: don't force LangChain where an easy alternative exists). The React app keeps its API contract; only colors and copy change.

**Tech Stack:** FastAPI + langchain-chroma + langchain-core + langgraph + langchain-anthropic (new), React 19 + Vite 8 + Tailwind v3, pytest (test-only), Docker multi-stage.

**Spec:** `docs/superpowers/specs/2026-12-23-interactive-chatbot-design.md`

## Global Constraints

- **No emojis anywhere** — UI copy, templates, replies (user amendment to the spec)
- `MIN_SIMILARITY` stays `0.4`; the `DOCUMENT` path (retrieve → `filter_hits` → generate) is behaviorally unchanged
- API contract stays `{answer, sources, model}`; non-RAG replies return `sources: []`
- Only new runtime dependency: `langchain-anthropic` (`langgraph` already installed); `pytest` is test-only
- All LLM calls go through the LLM gateway; the API key never reaches the browser
- Graph/LLM failures must surface as the same `502 {"detail": ...}` path — never a silent fallback to RAG
- Container runs with `-e TZ=Asia/Kolkata`
- Exactly five fixed intents — no extension machinery
- Deterministic replies and the clock stay plain Python — no LangChain/LangGraph wrapping where not required
- **Git:** baseline exists on branch `interactive-chatbot`; implementers commit their own task work on this branch only (local, never push) — required by the chosen subagent-driven method's review packages; never touch `main`
- Tests require `web/dist` to exist (backend mounts it at import); run `npm run build` in `web/` first if missing

## Review Focus

1. **LLM classifier replies chatty text instead of one word** → `parse_intent` garbage-rejection test, Task 1.
2. **"hi, how does Alice meet the Mad Hatter?" must classify `DOCUMENT`**, not `GREETING` → classifier template pins the rule (Task 1) and E2E case 8 proves it live (Task 4).
3. **Gateway down mid-request** must return `502 {"detail"}` with no retrieval attempted → Task 2 dispatch test with `classify_intent` raising.
4. **Container clock shows UTC instead of IST** → `docker exec date` check plus live time-answer check, Task 4.
5. **Restyle breaks the fetch contract or asset serving** → build gate in Task 3 plus `curl /`, `curl /assets/...`, and a live `/api/ask` in Task 4.

---

### Task 1: Intent parsing and LangChain classification

**Files:**
- Create: `tests/test_intents.py`
- Modify: `backend.py` (replace `ask_llm` approach with LangChain chain; add constants + two functions)
- Modify: `Dockerfile` (add `langchain-anthropic` to the pip line)

**Interfaces:**
- Consumes: LLM gateway via `ChatAnthropic(anthropic_api_url=LLM_BASE_URL, api_key=LLM_API_KEY, model=LLM_MODEL)`
- Produces (Task 2 relies on these exact names):
  - `VALID_INTENTS: set[str]` — `{"GREETING", "CAPABILITY", "DATETIME", "OUT_OF_SCOPE", "DOCUMENT"}`
  - `CLASSIFIER_TEMPLATE: ChatPromptTemplate` — `from_messages([("system", <pinned text>), ("human", "{question}")])`
  - `classifier_llm: ChatAnthropic` — constructor with `max_tokens=10`
  - `classifier_chain` — `CLASSIFIER_TEMPLATE | classifier_llm` (module attribute; the test seam)
  - `def parse_intent(raw: str) -> str` — normalize (strip, upper, first token, strip trailing punctuation), return member of `VALID_INTENTS`; raise `ValueError` otherwise
  - `def classify_intent(question: str) -> str` — `parse_intent(classifier_chain.invoke({"question": question}).content)`; propagates any chain/gateway exception

- [ ] **Step 1: Install dependencies (setup folded into the task that needs them)**

Run: `pip3 install --user --break-system-packages pytest langchain-anthropic`
Expected: `Successfully installed ... pytest ... langchain-anthropic ...`

- [ ] **Step 2: Write the failing tests**

Create `tests/test_intents.py`:

```python
import pytest
from langchain_core.messages import AIMessage

from backend import VALID_INTENTS, classify_intent, parse_intent


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("GREETING", "GREETING"),
        ("greeting", "GREETING"),
        (" document ", "DOCUMENT"),
        ("DATETIME\n", "DATETIME"),
        ("OUT_OF_SCOPE", "OUT_OF_SCOPE"),
        ("capability.", "CAPABILITY"),
    ],
)
def test_parse_intent_accepts_valid(raw, expected):
    assert parse_intent(raw) == expected
    assert parse_intent(raw) in VALID_INTENTS


def test_parse_intent_rejects_garbage():
    with pytest.raises(ValueError):
        parse_intent("I think you should ask about the weather")


def test_classify_intent_parses_chain_reply(monkeypatch):
    class FakeChain:
        def invoke(self, payload):
            assert payload == {"question": "hi, how does Alice meet the Hatter?"}
            return AIMessage(content=" document.")

    monkeypatch.setattr("backend.classifier_chain", FakeChain())
    assert classify_intent("hi, how does Alice meet the Hatter?") == "DOCUMENT"


def test_classify_intent_propagates_gateway_failure(monkeypatch):
    class FakeChain:
        def invoke(self, payload):
            raise RuntimeError("LLM gateway returned 503")

    monkeypatch.setattr("backend.classifier_chain", FakeChain())
    with pytest.raises(RuntimeError):
        classify_intent("hi")
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_intents.py -v`
Expected: FAIL — `ImportError: cannot import name 'VALID_INTENTS' from 'backend'`

- [ ] **Step 4: Implement in `backend.py`**

Add near the LLM constants (keep `LLM_*` env reading as-is):

- `VALID_INTENTS` as defined above
- `CLASSIFIER_SYSTEM` — exact text (becomes the template's system message):

```text
Classify the user's message for a document chatbot. Reply with exactly one word, nothing else, from: GREETING, CAPABILITY, DATETIME, OUT_OF_SCOPE, DOCUMENT.
GREETING = hellos, thanks, goodbyes, small talk with no request.
CAPABILITY = asks what the bot can do or who it is.
DATETIME = asks for the time, date, or day.
OUT_OF_SCOPE = asks the bot to DO or CREATE something beyond the fed data (write scripts, browse the web, skills, agents, MCP).
DOCUMENT = a question ABOUT content, including how-to questions about the documents — even if it opens with a greeting, if it contains a real question, reply DOCUMENT.
```

- `CLASSIFIER_TEMPLATE = ChatPromptTemplate.from_messages([("system", CLASSIFIER_SYSTEM), ("human", "{question}")])`
- `classifier_llm = ChatAnthropic(anthropic_api_url=LLM_BASE_URL, anthropic_api_key=LLM_API_KEY, model=LLM_MODEL, max_tokens=10)`
  (guard: if `LLM_BASE_URL`/`LLM_API_KEY` are empty strings, still construct — the gateway call will fail loudly at invoke time, which the 502 path handles)
- `classifier_chain = CLASSIFIER_TEMPLATE | classifier_llm`
- `parse_intent` and `classify_intent` per the Interfaces block — **delete** the old `ask_llm` if it exists; `generate()`'s httpx body stays for Task 2 to replace
- Add `langchain-anthropic` to the `Dockerfile` pip install line

- [ ] **Step 5: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_intents.py -v`
Expected: PASS — 9 passed

---

### Task 2: LangGraph dispatch — reply node, clock, and error paths

**Files:**
- Create: `tests/test_ask_dispatch.py`
- Modify: `backend.py` (graph builder, `local_reply`, `format_now`, rewrite `generate`, rewrite `ask`)

**Interfaces:**
- Consumes: Task 1's `classify_intent`, `filter_hits`, `retrieve` as they exist today
- Produces:
  - `def local_reply(intent: str) -> str` — exact templates (below); `ValueError` for `DOCUMENT`
  - `def format_now() -> str` — `f"{datetime.now():%A}, %B %d, %Y — %H:%M"`
  - `def generate(question: str, context: str) -> str` — now synchronous; `GEN_TEMPLATE | generator_llm` chain; raises on gateway failure
  - `GEN_TEMPLATE` — `from_messages([("system", <existing SYSTEM_PROMPT text, unchanged>), ("human", "Context passages:\n{context}\n\nQuestion: {question}")])`
  - `generator_llm: ChatAnthropic` — `max_tokens=1024`
  - `graph` — compiled `StateGraph` (module attribute); state is a `TypedDict` with `question: str`, `intent: str`, `answer: str`, `sources: list`, `hits: list`
  - updated `def ask(req: AskRequest)` — sync; 400 on empty; wraps `graph.invoke(...)` in try/except → `502 {"detail": str(exc)}`; returns `{"answer", "sources", "model"}` only (extra state keys dropped)

Graph shape (exact):

```
START → classify            # state.intent = classify_intent(question)
classify → route            # "retrieve" if intent == DOCUMENT else "reply"
reply → END                 # state.answer = local_reply(intent); sources = []
retrieve → route2           # hits = filter_hits(retrieve(question));
                            #   if empty: state.answer = "No matching results found.", sources=[], → END
                            #   else: state.hits = hits → "generate"
generate → END              # state.answer = generate(question, build_context(hits)); sources = [...]
```

Node bodies call module-level functions by name (`classify_intent(...)`, `retrieve(...)`, `generate(...)`) so tests can monkeypatch `backend.*`.

Exact templates (plain Python, no emoji):

```python
GREETING:    "Hey! I'm the document chatbot — ask me anything about the data I've been fed, or what time it is."
CAPABILITY:  "I answer questions about the data fed to me, tell you the date and time, and say hi back. I can't write scripts, browse the web, or run agents or skills — those are outside my lane."
OUT_OF_SCOPE: "I'm an assistant that can get your queries cleared on the data fed to me — try asking about that instead."
DATETIME:    format_now()
```

- [ ] **Step 1: Write the failing tests**

Create `tests/test_ask_dispatch.py`:

```python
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
        backend, "retrieve",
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
    doc = Document(page_content="the rabbit-hole went straight on", metadata={"source": "alice.md"})
    monkeypatch.setattr(backend, "retrieve", lambda q: [(doc, 0.50)])  # sim 0.50 >= 0.4

    monkeypatch.setattr(backend, "generate", lambda question, context: "Alice went down the hole.")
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
    assert r.json() == {"answer": "No matching results found.", "sources": [], "model": backend.LLM_MODEL}


def test_classify_failure_is_502_not_silent_rag(monkeypatch):
    def fake_classify(question):
        raise RuntimeError("LLM gateway returned 503")

    monkeypatch.setattr(backend, "classify_intent", fake_classify)
    r = client.post("/api/ask", json={"question": "hi"})
    assert r.status_code == 502
    assert "503" in r.json()["detail"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_ask_dispatch.py -v`
Expected: FAIL — `AttributeError` / 500s (`ask()` does not classify or graph yet)

- [ ] **Step 3: Implement in `backend.py`**

- `local_reply` and `format_now` per the Interfaces block (plain Python)
- `GEN_TEMPLATE`, `generator_llm`, `generate(question, context) -> str` — replace the httpx body; `SYSTEM_PROMPT` text unchanged
- `ChatState(TypedDict)` + `build_graph()` with the exact node/edge shape above; `graph = build_graph()` at module level after the node definitions
- Rewrite `ask()`: strip → 400 → `try: final = graph.invoke({"question": question}) except → 502 detail` → return `{"answer": final["answer"], "sources": final.get("sources", []), "model": LLM_MODEL}`
- Remove the old async `generate` httpx code and any leftover `ask_llm`

- [ ] **Step 4: Run the full backend suite**

Run: `python3 -m pytest tests/ -v`
Expected: PASS — all tests from Tasks 1–2 green (9 + 8)

---

### Task 3: Light, playful UI restyle

**Files:**
- Modify: `web/src/index.css`
- Modify: `web/src/App.tsx`
- Modify: `web/src/components/ChatMessage.tsx`
- Test: `npm run build` in `web/` (the task's gate — no component test framework exists, and adding one is out of scope)

**Interfaces:**
- Consumes: unchanged API contract (`answer`, `sources[].{rank,score,source,snippet}`, `model`)
- Produces: same contract; no component prop changes (`Message` type untouched)

- [ ] **Step 1: Restyle `index.css` to the light palette**

Keep the `@tailwind` directives. Replace the dark body block with a light warm scheme: off-white background (`#FAFAF9`) with a soft warm gradient wash (peach/rose, low opacity, `background-attachment: fixed`), text `zinc-800`, antialiased. Remove the near-black + indigo-glow block.

- [ ] **Step 2: Update classes and copy in `App.tsx`**

- Header: kicker in warm accent (`text-rose-500 uppercase tracking-wide`), title "Chat with your data", subtitle "I answer questions about the documents I've been fed — and I know what time it is."
- Empty state: "Nothing here yet — ask me something about the data, or what time it is."
- Placeholder: `Try: How does Alice meet the Mad Hatter?`
- Button label stays `Ask` / busy `…`; loading line: "Digging through the documents…"
- Input: light field (`bg-white`, `border-zinc-300`, focus `border-rose-400`), same `h-11`
- Submit button: `bg-rose-500 hover:bg-rose-400`, same `h-11`
- Error banner: `border-red-200 bg-red-50 text-red-700`, keeps `role="alert"`
- Form bar: `border-zinc-200 bg-zinc-50/90`
- Full-bleed padding, structure, and `api.ts` **unchanged**
- **No emoji characters anywhere in the file**

- [ ] **Step 3: Update classes in `ChatMessage.tsx`**

- User bubble: `bg-rose-500 text-white`
- Assistant card: `border-zinc-200 bg-white shadow-sm`
- Sources block: label "What I based this on" (`text-zinc-500`), source rows `border-zinc-100 bg-zinc-50`, keep `sim {score}` numerics and `whitespace-pre-wrap break-words`
- Model badge: `text-zinc-400`
- **No emoji characters anywhere in the file**

- [ ] **Step 4: Build gate**

Run: `cd web && npm run build`
Expected: PASS — `tsc` clean, Vite outputs `dist/`

---

### Task 4: Image rebuild, TZ, and the E2E matrix

**Files:**
- None created; runs the built artifact
- Consumes: Tasks 1–3 outputs, existing `Dockerfile` (with `langchain-anthropic` from Task 1), `.env`

- [ ] **Step 1: Rebuild the image**

Run (from `rag-based-ai-chatbot/`): `docker build -t rag-chatbot:latest .`
Expected: exit 0 — web stage rebuilds with new copy, pip layer re-runs (new dep)

- [ ] **Step 2: Recreate the container with TZ**

```bash
docker rm -f rag-chatbot 2>/dev/null
docker run -d --name rag-chatbot -p 8000:8000 --env-file .env \
  -e OLLAMA_HOST=http://host.docker.internal:11434 \
  -e TZ=Asia/Kolkata rag-chatbot:latest
```

Expected: `docker ps` shows Up; `docker exec rag-chatbot date` prints **IST** time, not UTC (Review Focus #4)

- [ ] **Step 3: Run the E2E matrix**

For each row: `curl -s -X POST localhost:8000/api/ask -H 'Content-Type: application/json' -d '{"question": "..."}'`

| # | Question | Expected |
|---|---|---|
| 1 | `hi` | 200, `sources: []`, answer starts `Hey!` |
| 2 | `what would you do` | 200, `sources: []`, answer contains `data fed to me` |
| 3 | `what's the time` | 200, answer matches `Weekday, Month DD, YYYY — HH:MM` |
| 4 | `write me a python script` | 200, `sources: []`, answer contains `queries cleared on the data fed to me` |
| 5 | `How does Alice meet the Mad Hatter?` | 200, `len(sources) == 5`, every `score >= 0.4`, answer is not the no-match message |
| 6 | `How do I configure AWS Lambda concurrency limits?` | 200, answer `No matching results found.`, `sources: []` |
| 7 | `how do I write a Lambda function` | answer is **either** RAG content **or** the no-match message — **never** the out-of-scope template (the approach-B failure case) |
| 8 | `hi, how does Alice meet the Mad Hatter?` | classified `DOCUMENT`: `len(sources) >= 1`, not the greeting reply (Review Focus #2) |

- [ ] **Step 4: Static serving check**

Run: `curl -s -o /dev/null -w '%{http_code}' localhost:8000/` and the same for the `index-*.js` / `index-*.css` paths from `web/dist/assets/`
Expected: `200` for all (Review Focus #5)

- [ ] **Step 5: Hand off for visual confirmation**

Ask the human partner to open `http://localhost:8000`, confirm the light playful restyle, send `hi` (friendly reply, no emoji), and send one document question (sources panel with `sim` values). Note that Playwright MCP is unavailable this session, so this visual check is theirs.

---

## Self-review notes (for the plan author)

- Spec coverage: router (T1–T2 as LangGraph per spec amendment 6), four non-RAG intents + exact out-of-scope wording (T2), TZ (T4), contract unchanged (T2 tests + T4), restyle (T3), no-emojis (Global Constraints + T3), seven→eight-case E2E matrix (T4), LangChain prompting + ChatAnthropic (spec amendment 5, T1–T2), no-forcing guidance (deterministic nodes plain Python).
- `filter_hits`/`retrieve`/`SYSTEM_PROMPT` text untouched — anti-goal pins the verified path.
- Old `ask_llm`/httpx generate are deleted in T1–T2, replaced by chain seams (`classifier_chain`, `generate`) the tests monkeypatch.

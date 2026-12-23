# Interactive Chatbot — Intent Routing + Playful UI Design

Date: 2026-12-23 · Status: **approved** (amendment: no emojis anywhere — UI, copy, or replies)

## Intent and why

Every message currently goes through retrieval, so "hi" fails the 0.4 similarity
floor and dead-ends with "No matching results found." The bot needs a small set
of basic conversational intents, a clear boundary for out-of-scope asks, and a
lighter, playful UI instead of the formal one.

## Goals

- Route every message by intent **before** retrieval: `GREETING`, `CAPABILITY`,
  `DATETIME`, `OUT_OF_SCOPE`, `DOCUMENT`
- Greetings / capability / out-of-scope → friendly **templated** replies
  (no retrieval, no generation call)
- Time / date / day → answered from the **local clock** (exact, instant)
- `DOCUMENT` → existing RAG path **unchanged** (retrieve → 0.4 filter → LLM)
- UI: **lighter colors + playful wording**; structure unchanged. **No emojis** (user amendment).

## Non-goals

- No multi-turn conversation memory
- No auth, no streaming; the only new dependency is `langchain-anthropic`
  (user-approved amendment 2026-12-23)
- No changes to retrieval, scoring, or `MIN_SIMILARITY` (0.4 stays)
- No keyword/regex routing rules

## Anti-goals

- Must not break the six verified E2E cases (good RAG, no-match, cosine scores)
- The LLM API key must never reach the browser
- No plugin or intent-extension machinery — five fixed intents

## Constraints

- Single Docker container (FastAPI + React), as built
- All LLM calls go to the LLM gateway; classifier failure uses the same 502
  `detail` path as generation failure (never a silent fallback to RAG)

## Approaches considered

| | Approach | Verdict |
|---|---|---|
| A | **LLM router** — the LLM classifies each message to one intent word | **Picked** — semantic, robust phrasing, safe for the AWS corpus |
| B | Keyword/regex rules | Rejected — "how do I write a Lambda function" is an in-scope AWS question but contains an out-of-scope keyword; would misroute |
| C | Hybrid (keyword fast-path + LLM tail) | Rejected as premature; upgrade path if A's ~1s latency ever annoys |

## Decisions (as decided with the user)

1. **`classify_intent()` in backend.py** — LLM call with a system prompt:
   classify the message, reply with exactly one word from the five intents.
   Prompt also instructs: a real document question counts as `DOCUMENT` even if
   it starts with a greeting; judge by the dominant intent.
2. **Dispatch table:**
   - `GREETING` → templated playful reply inviting a question about the data
   - `CAPABILITY` → templated self-description: greets, tells time, answers
     questions on the fed data; cannot script, browse, or run agents/skills
   - `DATETIME` → local clock, e.g. full weekday + date + time; container runs
     with `TZ=Asia/Kolkata` (add `-e TZ=Asia/Kolkata` to `docker run`)
   - `OUT_OF_SCOPE` → scope message in playful tone: assistant for queries on
     the data fed to it + a nudge toward a real document question
   - `DOCUMENT` → existing RAG path byte-for-byte
3. **API contract unchanged** — `{answer, sources, model}`; non-RAG replies
   return `sources: []` (frontend already renders that case)
4. **UI restyle (builder's call within "lighter + playful", no emojis)** —
   soft light background with a warm gradient wash, lighter accent, rounded
   friendly bubbles; playful copy throughout; sources panel keeps numeric
   `sim` clarity
5. **LLM calls via LangChain** (user amendment 2026-12-23) — both prompts become
   `ChatPromptTemplate`s; calls go through `langchain-anthropic`'s
   `ChatAnthropic` pointed at the LLM gateway (`anthropic_api_url` + key,
   model `your-model-name`), replacing the hand-rolled `httpx` in `ask_llm`/
   `generate`. `langgraph` (already installed) supplies the router.
6. **Routing as a LangGraph `StateGraph`** (user amendment) — nodes
   `classify → reply | retrieve → generate`, conditional edges on intent and
   on filter outcome. Deterministic steps (templates, clock) stay plain
   Python — per user guidance: *do not force LangChain/LangGraph where not
   required or an easy alternative exists.*
7. **Verification** — rebuild image, then extend the E2E matrix:
   `hi` → greeting · `what would you do` → capability · `what's the time` →
   clock · `write me a python script` → out-of-scope · Alice question → RAG
   with 5 sources · AWS-limits question → no-match · **"how do I write a
   Lambda function" → must stay RAG** (the case approach B fails)

## What's left to the builder

- Exact copy wording and palette shades (taste calls; no emojis)
- Classifier prompt wording (enforce single-word output)
- Datetime string formatting details

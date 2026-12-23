# RAG Chatbot

> Ask questions about your documents — a local retrieval-augmented chatbot with an intent-aware router, grounded answers that cite their sources, and a bring-your-own-LLM backend.

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![React 19](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![LangChain + LangGraph](https://img.shields.io/badge/LangChain-LangGraph-1C3C3C)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![tests](https://img.shields.io/badge/tests-17%20passed-brightgreen?logo=pytest&logoColor=white)

## What it does

- **Five-intent router (LangGraph)** — greetings, capability questions, date/time, out-of-scope asks, and document questions each take the right path before any retrieval happens
- **Grounded answers** — top-5 retrieval from a local Chroma store behind a similarity floor; off-corpus questions get *"No matching results found."* instead of a hallucination
- **Bring-your-own LLM** — classification and generation call any endpoint that speaks the Anthropic Messages API (`LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`)
- **Local embeddings** — Ollama (`embeddinggemma`) runs on your machine; the vector store never leaves it
- **Playful chat UI** — React + Tailwind, served from the same container

## Architecture

```text
Browser (React) ──► FastAPI ──► LangGraph StateGraph
                                 ├─ classify ──► reply templates / local clock ──► END
                                 └─ DOCUMENT ──► Chroma top-5 ──► similarity floor
                                                        └─► LLM generate ──► END
Embeddings: Ollama (local)     Chat/LLM: your endpoint (see below)
```

## LLM options (self-host or cloud)

Generation and classification need an **Anthropic-compatible** chat endpoint (`POST …/v1/messages`). Pick whatever fits:

| Option | How |
|---|---|
| **Self-hosted, fully local** | Run a model with Ollama or vLLM behind an Anthropic-format gateway (e.g. LiteLLM), point `LLM_BASE_URL` at it |
| **Cloud provider** | Any hosted model served through an Anthropic-compatible API or proxy — set URL, key, and model name |
| **Your own gateway** | Any internal endpoint that speaks the same wire format |

Embeddings are independent of this choice: they always run locally through Ollama.

## Quickstart

**Prerequisites:** Docker, [Ollama](https://ollama.com) running with `ollama pull embeddinggemma`, and Python 3.12+ for the one-time ingest.

```bash
git clone https://github.com/sainathac/rag-based-ai-chatbot.git
cd rag-based-ai-chatbot

# 1. configure your LLM endpoint
cp .env.example .env        # then edit .env

# 2. add your corpus — drop any .md files under data/ (subfolders fine, not tracked)
#    example: cp ~/path/to/your/docs/*.md data/

# 3. build the vector store (one-time, ~1 min)
python3 -m pip install langchain-community langchain-chroma langchain-ollama langchain-text-splitters
python3 main.py             # writes ./chroma from data/**.md

# 4. build and run the chatbot
docker build -t rag-chatbot .
docker run -d -p 8000:8000 --env-file .env \
  -e OLLAMA_HOST=http://host.docker.internal:11434 \
  -e TZ=Asia/Kolkata rag-chatbot

open http://localhost:8000
```

Ask it a question about your documents — or type `hi`, ask the time, and try an out-of-scope request to see the router work.

## Configuration

| Variable | Where | Purpose |
|---|---|---|
| `LLM_BASE_URL` | `.env` | Anthropic-compatible endpoint base URL |
| `LLM_API_KEY` | `.env` | API key for that endpoint (never leaves the backend) |
| `LLM_MODEL` | `.env` | Model name for classification + generation |
| `OLLAMA_HOST` | `docker run -e` | Where the container reaches host Ollama |
| `TZ` | `docker run -e` | Clock shown by the date/time intent |
| `MIN_SIMILARITY` | `main.py` | Cosine floor below which hits are discarded (default `0.4`) |

## Project structure

```text
├── main.py            # ingest + retrieve CLI (load → split → embed → Chroma)
├── backend.py         # FastAPI + LangGraph router + LangChain prompt chains
├── web/               # React 19 + Vite + Tailwind chat UI
├── data/              # your .md corpus lives here (untracked — drop files in)
├── tests/             # 17 pytest tests (intent parsing + dispatch)
└── Dockerfile         # multi-stage: node build → python serve
```

## Tech stack

| Layer | Choice |
|---|---|
| API + routing | FastAPI · LangGraph · LangChain prompt templates |
| Retrieval | Chroma · `langchain-chroma` · Ollama embeddings |
| LLM calls | `langchain-anthropic` (Anthropic wire format, any endpoint) |
| UI | React 19 · Vite · Tailwind CSS v3 · TypeScript |
| Tests | pytest (17) · Vite production build as the UI gate |
| Packaging | Docker multi-stage |

## Tests

```bash
python3 -m pytest tests/     # 17 passed
```

---

Maintainer: [@sainathac](https://github.com/sainathac)

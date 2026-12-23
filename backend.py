"""FastAPI backend for the RAG chatbot: serves the built frontend + /api/ask.

Retrieval is local (Chroma vectors + Ollama embeddings on the host, reached via
host.docker.internal). LLM calls (classification + generation) go through
langchain-anthropic's ChatAnthropic against the LLM gateway — credentials
arrive through LLM_* env vars and never reach the browser. Dispatch is a
LangGraph StateGraph; deterministic replies and the clock stay plain Python.
"""
import os
from datetime import datetime
from pathlib import Path
from typing import TypedDict

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from langchain_anthropic import ChatAnthropic
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from main import CHROMA_PATH, TOP_K, embeddings, filter_hits

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "").rstrip("/")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "your-model-name")

SYSTEM_PROMPT = (
    "You are a careful research assistant. Answer the question using ONLY the "
    "provided context passages. If the context does not contain the answer, say "
    "so plainly. Keep a formal tone and quote briefly where useful."
)

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="RAG Chatbot API")


class AskRequest(BaseModel):
    question: str


# ------------------------------------------------------------------ Task 1: intent
VALID_INTENTS = {"GREETING", "CAPABILITY", "DATETIME", "OUT_OF_SCOPE", "DOCUMENT"}

CLASSIFIER_SYSTEM = (
    "Classify the user's message for a document chatbot. Reply with exactly one "
    "word, nothing else, from: GREETING, CAPABILITY, DATETIME, OUT_OF_SCOPE, DOCUMENT.\n"
    "GREETING = hellos, thanks, goodbyes, small talk with no request.\n"
    "CAPABILITY = asks what the bot can do or who it is.\n"
    "DATETIME = asks for the time, date, or day.\n"
    "OUT_OF_SCOPE = asks the bot to DO or CREATE something beyond the fed data "
    "(write scripts, browse the web, skills, agents, MCP).\n"
    "DOCUMENT = a question ABOUT content, including how-to questions about the "
    "documents — even if it opens with a greeting, if it contains a real "
    "question, reply DOCUMENT."
)

CLASSIFIER_TEMPLATE = ChatPromptTemplate.from_messages(
    [("system", CLASSIFIER_SYSTEM), ("human", "{question}")]
)
classifier_llm = ChatAnthropic(
    anthropic_api_url=LLM_BASE_URL,
    anthropic_api_key=LLM_API_KEY,
    model=LLM_MODEL,
    max_tokens=300,  # thinking blocks eat budget; 10 left the text empty
)
classifier_chain = CLASSIFIER_TEMPLATE | classifier_llm


def _message_text(message) -> str:
    """AIMessage.content is a str, or a list of content blocks in langchain-core 1.x."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") if isinstance(block, dict) else str(block)
        for block in content
    )


def parse_intent(raw: str) -> str:
    text = raw.upper()
    if not text.strip():
        raise ValueError(f"empty intent reply: {raw!r}")
    # thinking models + the gateway can wrap or truncate the word ("GREETINGuser")
    # — find any known intent rather than demanding an exact first token
    for intent in sorted(VALID_INTENTS, key=len, reverse=True):
        if intent in text:
            return intent
    raise ValueError(f"not a valid intent: {raw!r}")


def classify_intent(question: str) -> str:
    return parse_intent(_message_text(classifier_chain.invoke({"question": question})))


# ------------------------------------------------------------- retrieval (existing)
def retrieve(question: str):
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    return db.similarity_search_with_score(question, k=TOP_K)


def build_context(hits) -> str:
    parts = []
    for i, (doc, score) in enumerate(hits, 1):
        source = Path(doc.metadata.get("source", "unknown")).name
        parts.append(
            f"[Passage {i}] (source: {source}, similarity: {score:.3f})\n{doc.page_content}"
        )
    return "\n\n".join(parts)


# ------------------------------------------------------------- Task 2: generation
GEN_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Context passages:\n{context}\n\nQuestion: {question}"),
    ]
)
generator_llm = ChatAnthropic(
    anthropic_api_url=LLM_BASE_URL,
    anthropic_api_key=LLM_API_KEY,
    model=LLM_MODEL,
    max_tokens=1024,
)


def generate(question: str, context: str) -> str:
    if not LLM_API_KEY or not LLM_BASE_URL:
        raise RuntimeError("LLM_BASE_URL / LLM_API_KEY are not set")
    message = (GEN_TEMPLATE | generator_llm).invoke(
        {"context": context, "question": question}
    )
    return _message_text(message)


# -------------------------------------------------- Task 2: plain-Python replies
def format_now() -> str:
    return datetime.now().strftime("%A, %B %d, %Y — %H:%M")


def local_reply(intent: str) -> str:
    if intent == "GREETING":
        return (
            "Hey! I'm the document chatbot — ask me anything about the data "
            "I've been fed, or what time it is."
        )
    if intent == "CAPABILITY":
        return (
            "I answer questions about the data fed to me, tell you the date and "
            "time, and say hi back. I can't write scripts, browse the web, or run "
            "agents or skills — those are outside my lane."
        )
    if intent == "OUT_OF_SCOPE":
        return (
            "I'm an assistant that can get your queries cleared on the data fed "
            "to me — try asking about that instead."
        )
    if intent == "DATETIME":
        return format_now()
    raise ValueError(f"local_reply has no template for {intent!r}")


# ---------------------------------------------- Task 2: LangGraph dispatch graph
class ChatState(TypedDict, total=False):
    question: str
    intent: str
    answer: str
    sources: list
    hits: list


def _node_classify(state: ChatState) -> dict:
    return {"intent": classify_intent(state["question"])}


def _route_after_classify(state: ChatState) -> str:
    return "retrieve" if state["intent"] == "DOCUMENT" else "reply"


def _node_reply(state: ChatState) -> dict:
    return {"answer": local_reply(state["intent"]), "sources": []}


def _node_retrieve(state: ChatState) -> dict:
    hits = filter_hits(retrieve(state["question"]))
    if not hits:
        return {"answer": "No matching results found.", "sources": []}
    return {"hits": hits}


def _route_after_retrieve(state: ChatState) -> str:
    return "generate" if state.get("hits") else END


def _node_generate(state: ChatState) -> dict:
    hits = state["hits"]
    answer = generate(state["question"], build_context(hits))
    sources = [
        {
            "rank": i,
            "score": round(1.0 - float(dist), 4),  # display similarity, not distance
            "source": Path(doc.metadata.get("source", "?")).name,
            "snippet": doc.page_content.replace("\n", " ")[:240],
        }
        for i, (doc, dist) in enumerate(hits, 1)
    ]
    return {"answer": answer, "sources": sources}


def build_graph():
    g = StateGraph(ChatState)
    g.add_node("classify", _node_classify)
    g.add_node("reply", _node_reply)
    g.add_node("retrieve", _node_retrieve)
    g.add_node("generate", _node_generate)
    g.add_edge(START, "classify")
    g.add_conditional_edges(
        "classify", _route_after_classify, {"retrieve": "retrieve", "reply": "reply"}
    )
    g.add_edge("reply", END)
    g.add_conditional_edges(
        "retrieve", _route_after_retrieve, {"generate": "generate", END: END}
    )
    g.add_edge("generate", END)
    return g.compile()


graph = build_graph()


# ------------------------------------------------------------------------ API
@app.post("/api/ask")
def ask(req: AskRequest):
    question = req.question.strip()
    if not question:
        return JSONResponse(status_code=400, content={"detail": "Question is empty."})
    try:
        final = graph.invoke({"question": question})
    except Exception as exc:  # surfaced to the UI as ApiError(detail)
        return JSONResponse(status_code=502, content={"detail": str(exc)})
    return {
        "answer": final.get("answer", ""),
        "sources": final.get("sources", []),
        "model": LLM_MODEL,
    }


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")

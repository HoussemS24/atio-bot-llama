from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings


ROOT_DIR = Path(__file__).resolve().parents[1]
DB_DIR = ROOT_DIR / "database"
LOG_FILE = ROOT_DIR / "chatbot_activity.log"

COLLECTION_NAME = "atio"
CHAT_MODEL = "llama3"
EMBED_MODEL = "nomic-embed-text"


# ---------------------------
# Logging
# ---------------------------
_logger = logging.getLogger("atio_chatbot")
_logger.setLevel(logging.INFO)
_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
_handler.setFormatter(logging.Formatter("%(message)s"))
_logger.addHandler(_handler)


def append_activity_log(user_text: str, mode: str, answer: str) -> None:
    ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    safe_user = user_text.replace("\n", " ").replace("\r", " ").strip()
    safe_answer = answer.replace("\n", " ").replace("\r", " ").strip()
    # Avoid unbounded log lines
    if len(safe_user) > 2000:
        safe_user = safe_user[:2000] + "…"
    if len(safe_answer) > 4000:
        safe_answer = safe_answer[:4000] + "…"
    _logger.info(f'[{ts}] User: "{safe_user}" | Mode: [{mode}] | Answer: "{safe_answer}"')


# ---------------------------
# App models
# ---------------------------
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    answer: str
    mode: str


# ---------------------------
# Core services
# ---------------------------
_llm = ChatOllama(model=CHAT_MODEL, temperature=0)
_embeddings = OllamaEmbeddings(model=EMBED_MODEL)
_vectordb: Optional[Chroma] = None


def _load_vectordb() -> Chroma:
    if not DB_DIR.exists():
        raise RuntimeError("database/ not found. Run: python src/ingest.py")

    # Chroma constructor signature changes across versions; handle both
    try:
        return Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=str(DB_DIR),
            embedding_function=_embeddings,
        )
    except TypeError:
        return Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=str(DB_DIR),
            embedding=_embeddings,
        )


def _classify_intent(user_text: str) -> bool:
    """
    Returns True => domain question (use RAG), False => smalltalk/direct chat.
    """
    prompt = (
        "You are a router for a chatbot.\n"
        "Decide if the user message is a question about the company 'atio', its services/solutions, "
        "Industrial IoT, software, contact/location, partnerships, training, support, or related topics.\n"
        "Answer EXACTLY one token:\n"
        "- YES (domain question)\n"
        "- NO (greeting/smalltalk/unrelated)\n"
        f"User message: {user_text}\n"
        "Answer:"
    )
    out = _llm.invoke(prompt).content.strip().upper()
    return out.startswith("YES")


def _rag_answer(user_text: str, k: int = 4) -> str:
    assert _vectordb is not None
    docs = _vectordb.similarity_search(user_text, k=k)

    context = "\n\n---\n\n".join(
        [f"Quelle: {d.metadata.get('source', 'unbekannt')}\n{d.page_content}" for d in docs]
    )

    rag_prompt = (
        "Du bist der ATIO Chatbot.\n"
        "Beantworte die Frage anhand des folgenden Kontexts.\n"
        "- Antworte auf Deutsch.\n"
        "- Nutze nur Informationen aus dem Kontext.\n"
        "- Wenn die Antwort nicht im Kontext enthalten ist, sage das klar und biete an, ATIO zu kontaktieren "
        "(Tel +49 731 96 33 99-0, info@atio.de, Karlstraße 37, 89073 Ulm).\n\n"
        f"KONTEXT:\n{context}\n\n"
        f"FRAGE:\n{user_text}\n\n"
        "ANTWORT:"
    )
    return _llm.invoke(rag_prompt).content.strip()


def _chat_answer(user_text: str) -> str:
    prompt = (
        "Du bist der ATIO Chatbot.\n"
        "Antworte kurz, höflich und ohne RAG.\n"
        "Antwortsprache: Deutsch.\n\n"
        f"Nutzer: {user_text}\n"
        "Antwort:"
    )
    return _llm.invoke(prompt).content.strip()


# ---------------------------
# FastAPI app
# ---------------------------
app = FastAPI(title="atio-bot-llama", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for local testing widget
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    global _vectordb
    try:
        _vectordb = _load_vectordb()
    except Exception:
        _vectordb = None  # will raise on first RAG call


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "db_present": DB_DIR.exists(),
        "db_loaded": _vectordb is not None,
        "chat_model": CHAT_MODEL,
        "embed_model": EMBED_MODEL,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    user_text = (req.message or "").strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="Empty message")

    try:
        use_rag = _classify_intent(user_text)
        if use_rag:
            if _vectordb is None:
                raise RuntimeError("Vector DB not loaded. Run: python src/ingest.py")
            answer = _rag_answer(user_text)
            mode = "RAG"
        else:
            answer = _chat_answer(user_text)
            mode = "CHAT"

        append_activity_log(user_text, mode, answer)
        return ChatResponse(answer=answer, mode=mode)

    except Exception as e:
        # Log failures too
        append_activity_log(user_text, "ERROR", str(e))
        raise HTTPException(status_code=500, detail=str(e))

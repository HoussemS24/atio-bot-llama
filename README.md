# atio-bot-llama (Hybrid Chatbot Backend)

Production-ready FastAPI backend for the company **atio** using **Ollama (local Llama 3)** + **ChromaDB** with a **Hybrid Router (Smalltalk vs RAG)**.

## 1) Prerequisites

1. Install **Ollama** (local LLM runtime).
2. Pull the required models:

```bash
ollama pull llama3
ollama pull nomic-embed-text
```

Ensure Ollama is running (default: http://localhost:11434).

## 2) Install Python dependencies

From the project root:

```bash
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## 3) Build the vector database (ingestion)

This reads all `.txt` files in `data/` and creates a persistent ChromaDB in `database/`.

```bash
python src/ingest.py
```

## 4) Start the API server

```bash
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

- Health check: `GET http://localhost:8000/health`
- Chat endpoint: `POST http://localhost:8000/chat`

Example request:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d "{\"message\": \"Was macht atio?\"}"
```

## 5) Test in the browser

Open `test_widget.html` in your browser. It calls `http://localhost:8000/chat`.

## 6) Logging

All requests are appended to:

- `chatbot_activity.log`

Format:

`[TIMESTAMP] User: "..." | Mode: [RAG/CHAT] | Answer: "..."`

## Notes

- Router: Llama 3 returns `YES` (domain) vs `NO` (smalltalk).
- RAG: Top-k similarity search from ChromaDB with Ollama embeddings.

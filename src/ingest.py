from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings


@dataclass(frozen=True)
class Settings:
    chunk_size: int = 800
    chunk_overlap: int = 100
    collection_name: str = "atio"
    embedding_model: str = "nomic-embed-text"


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DB_DIR = ROOT_DIR / "database"


def _iter_txt_files(data_dir: Path) -> Iterable[Path]:
    for p in sorted(data_dir.rglob("*.txt")):
        if p.name.startswith("."):
            continue
        yield p


def _read_text(path: Path) -> str:
    # Be tolerant to imperfect encodings
    raw = path.read_bytes()
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """
    Character-based chunker with overlap.
    - Deterministic
    - No extra dependencies
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be < chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks


def build_documents(settings: Settings) -> List[Document]:
    docs: List[Document] = []
    for path in _iter_txt_files(DATA_DIR):
        content = _read_text(path)
        pieces = chunk_text(content, settings.chunk_size, settings.chunk_overlap)
        for i, piece in enumerate(pieces):
            docs.append(
                Document(
                    page_content=piece,
                    metadata={"source": path.name, "chunk": i},
                )
            )
    return docs


def reset_database() -> None:
    if DB_DIR.exists():
        shutil.rmtree(DB_DIR)
    DB_DIR.mkdir(parents=True, exist_ok=True)


def ingest() -> None:
    settings = Settings()
    reset_database()

    documents = build_documents(settings)
    if not documents:
        raise RuntimeError(f"No .txt files found in {DATA_DIR}")

    embeddings = OllamaEmbeddings(model=settings.embedding_model)

    # LangChain Chroma API has slight variations across versions; try both signatures.
    try:
        vectordb = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            persist_directory=str(DB_DIR),
            collection_name=settings.collection_name,
        )
    except TypeError:
        vectordb = Chroma.from_documents(
            documents=documents,
            embedding_function=embeddings,
            persist_directory=str(DB_DIR),
            collection_name=settings.collection_name,
        )

    # Persist if method exists (older versions)
    persist = getattr(vectordb, "persist", None)
    if callable(persist):
        persist()

    print("✅ Ingestion completed")
    print(f"- Files: {len(list(_iter_txt_files(DATA_DIR)))}")
    print(f"- Chunks: {len(documents)}")
    print(f"- DB dir: {DB_DIR}")


if __name__ == "__main__":
    ingest()

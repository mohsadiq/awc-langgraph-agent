from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

from awc_agent.config import Settings, get_settings
from awc_agent.rag.chunking import Chunk, chunk_documents
from awc_agent.rag.loaders import load_markdown_dir, load_pdf_dir


def build_chunks(data_dir: Path) -> list[Chunk]:
    docs = load_markdown_dir(data_dir / "docs") + load_pdf_dir(data_dir / "pdfs")
    return chunk_documents(docs)


def get_vector_store(
    settings: Settings | None = None, embeddings: Embeddings | None = None
) -> Chroma:
    s = settings or get_settings()
    return Chroma(
        collection_name=s.chroma_collection,
        embedding_function=embeddings
        or OllamaEmbeddings(model=s.embedding_model, base_url=s.ollama_base_url),
        persist_directory=str(s.chroma_dir),
    )


def index_chunks(store: Chroma, chunks: list[Chunk]) -> tuple[int, int]:
    """Upsert chunks and delete ones that no longer exist. Returns (upserted, deleted)."""
    new_ids = [c.id for c in chunks]
    stale = set(store.get(include=[])["ids"]) - set(new_ids)
    if stale:
        store.delete(ids=list(stale))

    docs = [Document(page_content=c.text, metadata=c.metadata, id=c.id) for c in chunks]
    store.add_documents(docs, ids=new_ids)
    return len(chunks), len(stale)

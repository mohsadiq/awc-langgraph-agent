from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

from awc_agent.config import Settings, get_settings


def get_vector_store(
    settings: Settings | None = None, embeddings: Embeddings | None = None
) -> Chroma:
    """Open the document index. awc-docs-pipeline builds it; the agent only reads it."""
    s = settings or get_settings()
    return Chroma(
        collection_name=s.chroma_collection,
        embedding_function=embeddings
        or OllamaEmbeddings(model=s.embedding_model, base_url=s.ollama_base_url),
        persist_directory=str(s.chroma_dir),
    )

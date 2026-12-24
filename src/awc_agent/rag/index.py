from awc_docs_pipeline.index import index_embedding_model
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings

from awc_agent.config import Settings, get_settings


def _embeddings(s: Settings) -> Embeddings:
    built_with = index_embedding_model(s.chroma_dir)
    if built_with and built_with != s.embedding_model:
        raise ValueError(
            f"The document index was built with {built_with}, but EMBEDDING_MODEL is "
            f"{s.embedding_model}. Run awc-docs-pipeline to rebuild it."
        )
    if s.embedding_provider == "openai":
        return OpenAIEmbeddings(
            model=s.embedding_model,
            api_key=s.require_openai_key("EMBEDDING_PROVIDER"),
            # Send plain text, as the pipeline does, instead of downloading a tokenizer first.
            check_embedding_ctx_length=False,
        )
    return OllamaEmbeddings(model=s.embedding_model, base_url=s.ollama_base_url)


def get_vector_store(
    settings: Settings | None = None, embeddings: Embeddings | None = None
) -> Chroma:
    """Open the document index. awc-docs-pipeline builds it; the agent only reads it."""
    s = settings or get_settings()
    return Chroma(
        collection_name=s.chroma_collection,
        embedding_function=embeddings or _embeddings(s),
        persist_directory=str(s.chroma_dir),
    )

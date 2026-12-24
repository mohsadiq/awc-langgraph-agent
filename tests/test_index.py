"""The pipeline writes the index and the agent reads it, so their formats must match."""

from pathlib import Path

import pytest
from awc_docs_pipeline.manifest import IndexSettings
from awc_docs_pipeline.retrieval import load_questions
from awc_docs_pipeline.run import Outcome, run_pipeline
from langchain_core.embeddings import DeterministicFakeEmbedding

from awc_agent.config import Settings
from awc_agent.rag.answer import citation_label
from awc_agent.rag.index import get_vector_store
from awc_agent.rag.retriever import HybridRetriever

ROOT = Path(__file__).parents[1]


def test_agent_can_search_an_index_built_by_the_pipeline(tmp_path):
    index, embeddings = tmp_path / "index", DeterministicFakeEmbedding(size=16)

    result = run_pipeline(
        ROOT / "data", index, IndexSettings(), embeddings.embed_documents, None, min_hit_rate=1.0
    )
    retriever = HybridRetriever(get_vector_store(Settings(chroma_dir=index), embeddings))

    assert result.outcome is Outcome.PUBLISHED
    assert not [f.path for f in result.files if f.reason]
    assert len(retriever.docs) == result.staged.chunks_embedded
    labels = {citation_label(d) for d in retriever.docs}
    assert {"[POL-001 §1. Return windows]", "[CAT-2025 p.2]"} <= labels
    questions = load_questions(ROOT / "evals" / "retrieval.jsonl")
    assert {i for q in questions for i in q.expected} <= {
        d.metadata["doc_id"] for d in retriever.docs
    }


def test_index_built_with_another_model_is_refused(tmp_path):
    index, embeddings = tmp_path / "index", DeterministicFakeEmbedding(size=16)
    built_with = IndexSettings(embedding_model="nomic-embed-text")
    run_pipeline(ROOT / "data", index, built_with, embeddings.embed_documents, None, 1.0)
    settings = Settings(
        chroma_dir=index,
        embedding_provider="openai",
        embedding_model="text-embedding-3-small",
        openai_api_key="sk-test",
    )

    with pytest.raises(ValueError, match="built with nomic-embed-text.*awc-docs-pipeline"):
        get_vector_store(settings)

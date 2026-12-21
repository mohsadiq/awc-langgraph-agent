from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from awc_agent.config import Settings
from awc_agent.rag.chunking import Chunk
from awc_agent.rag.index import get_vector_store, index_chunks
from awc_agent.rag.retriever import HybridRetriever, reciprocal_rank_fusion, tokenize


def test_tokenize_keeps_product_codes():
    assert tokenize("Is the Touring-1000 in order SO71774?") == [
        "is",
        "the",
        "touring-1000",
        "in",
        "order",
        "so71774",
    ]


def test_rrf_ranks_docs_found_by_both_lists_first():
    a, b, c = (Document(id=x, page_content=x) for x in "abc")

    fused = reciprocal_rank_fusion([[a, b], [c, b]])

    assert [d.id for d in fused][0] == "b"


def _retriever(tmp_path) -> HybridRetriever:
    store = get_vector_store(Settings(chroma_dir=tmp_path), DeterministicFakeEmbedding(size=16))
    index_chunks(
        store,
        [
            Chunk("FAQ-001-000", "Track your order SO71774 online.", {"doc_type": "faq"}),
            Chunk("POL-001-000", "Helmets can be returned within 30 days.", {"doc_type": "policy"}),
            Chunk("POL-002-000", "Bundle discounts apply to bikes.", {"doc_type": "policy"}),
        ],
    )
    return HybridRetriever(store, k=3)


def test_exact_code_match_ranks_first(tmp_path):
    results = _retriever(tmp_path).invoke("where is SO71774")

    assert results[0].id == "FAQ-001-000"


def test_metadata_filter_applies_to_both_searches(tmp_path):
    results = _retriever(tmp_path).invoke("order helmets bikes", where={"doc_type": "policy"})

    assert {d.metadata["doc_type"] for d in results} == {"policy"}

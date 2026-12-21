from langchain_core.embeddings import DeterministicFakeEmbedding

from awc_agent.config import Settings
from awc_agent.rag.chunking import Chunk
from awc_agent.rag.index import get_vector_store, index_chunks


def _chunk(i: int) -> Chunk:
    return Chunk(id=f"POL-999-{i:03d}", text=f"chunk {i}", metadata={"doc_id": "POL-999"})


def _store(tmp_path):
    return get_vector_store(Settings(chroma_dir=tmp_path), DeterministicFakeEmbedding(size=16))


def test_reindex_is_idempotent(tmp_path):
    chunks = [_chunk(i) for i in range(3)]

    index_chunks(_store(tmp_path), chunks)
    index_chunks(_store(tmp_path), chunks)

    assert len(_store(tmp_path).get(include=[])["ids"]) == 3


def test_reindex_removes_stale_chunks(tmp_path):
    index_chunks(_store(tmp_path), [_chunk(i) for i in range(3)])

    upserted, deleted = index_chunks(_store(tmp_path), [_chunk(0)])

    assert (upserted, deleted) == (1, 1 + 1)
    assert _store(tmp_path).get(include=[])["ids"] == ["POL-999-000"]

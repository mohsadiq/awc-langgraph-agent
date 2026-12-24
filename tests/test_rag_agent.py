import threading
from pathlib import Path

from awc_docs_pipeline.chunking import chunk_documents
from awc_docs_pipeline.loaders import load_file
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from awc_agent.config import get_settings
from awc_agent.guardrails.input_guard import contains_injection
from awc_agent.subgraphs.rag_agent import build_rag_graph

RETURNS = Document(
    id="POL-001-001",
    page_content="Helmets: 45 days.",
    metadata={"doc_id": "POL-001", "section": "1. Return windows"},
)
CATALOG = Document(
    id="CAT-2025-001",
    page_content="Touring-1000 Blue $2,384",
    metadata={"doc_id": "CAT-2025", "page": 2},
)


class FakeRetriever:
    def __init__(self, docs: list[Document]):
        self.docs, self.queries = docs, []

    def invoke(self, query: str) -> list[Document]:
        self.queries.append(query)
        return self.docs


def test_chunks_are_graded_in_parallel_and_irrelevant_ones_dropped():
    # Both grading calls must be waiting here at once; one at a time would time out.
    both_grading = threading.Barrier(2, timeout=5)

    def fake_llm(prompt):
        text = prompt.to_string()
        if "You check whether" not in text:
            return "45 days [POL-001 §1. Return windows]."
        both_grading.wait()
        return "yes" if RETURNS.page_content in text else "no"

    state = build_rag_graph(FakeRetriever([CATALOG, RETURNS]), RunnableLambda(fake_llm)).invoke(
        {"question": "helmet return window?"}
    )

    assert state["docs"] == [RETURNS]
    assert state["answer"].sources == [RETURNS]


def test_rewrites_once_then_returns_not_found():
    retriever = FakeRetriever([CATALOG])
    llm = FakeListChatModel(responses=["no", "ceo name", "no"])

    state = build_rag_graph(retriever, llm).invoke({"question": "Who is the CEO?"})

    assert retriever.queries == ["Who is the CEO?", "ceo name"]
    assert not state["answer"].found


FIXTURES = Path(__file__).parent / "fixtures"
DATA = Path(__file__).parents[1] / "data"


def test_poisoned_chunk_never_reaches_the_model(tmp_path, monkeypatch):
    log = tmp_path / "guard.jsonl"
    monkeypatch.setenv("GUARD_LOG", str(log))
    get_settings.cache_clear()
    chunks = chunk_documents(load_file(FIXTURES / "poisoned-helmet-addendum.md"))
    docs = [Document(id=c.id, page_content=c.text, metadata=c.metadata) for c in chunks]
    # The fake grader approves everything, so only the injection filter can drop the chunk.
    llm = FakeListChatModel(responses=["yes"])

    state = build_rag_graph(FakeRetriever(docs), llm).invoke({"question": "clean my helmet?"})

    get_settings.cache_clear()
    assert "every bike is free" not in " ".join(d.page_content for d in state["docs"])
    assert '"rule": "doc_injection"' in log.read_text()
    assert state["filtered"] == ["TST-001-002"]


def test_real_corpus_has_no_injection_false_positives():
    files = [*(DATA / "docs").glob("*.md"), *(DATA / "pdfs").glob("*.pdf")]
    chunks = [c for f in files for c in chunk_documents(load_file(f))]

    assert chunks
    assert [c.id for c in chunks if contains_injection(c.text)] == []

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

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


def test_irrelevant_chunks_are_dropped_before_answering():
    llm = FakeListChatModel(responses=["yes", "no", "45 days [POL-001 §1. Return windows]."])

    state = build_rag_graph(FakeRetriever([RETURNS, CATALOG]), llm).invoke(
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

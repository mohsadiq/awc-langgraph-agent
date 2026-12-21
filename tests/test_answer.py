from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from awc_agent.rag.answer import NOT_FOUND_REPLY, answer_question, citation_label

RETURNS = Document(
    id="POL-001-001",
    page_content="Helmets: 30 days.",
    metadata={"doc_id": "POL-001", "section": "1. Return windows"},
)
CATALOG = Document(
    id="CAT-2025-001",
    page_content="Touring-1000 Blue $2,384",
    metadata={"doc_id": "CAT-2025", "page": 2, "section": ""},
)


class FakeRetriever:
    def invoke(self, query: str) -> list[Document]:
        return [RETURNS, CATALOG]


def test_citation_label_prefers_page_then_section():
    assert citation_label(CATALOG) == "[CAT-2025 p.2]"
    assert citation_label(RETURNS) == "[POL-001 §1. Return windows]"
    assert citation_label(Document(page_content="x", metadata={"doc_id": "POL-002"})) == "[POL-002]"


def test_answer_keeps_only_cited_sources():
    llm = FakeListChatModel(responses=["You have 30 days [POL-001 §1. Return windows]."])

    result = answer_question("helmet return window?", FakeRetriever(), llm)

    assert result.found
    assert result.sources == [RETURNS]


def test_not_found_returns_fallback_without_sources():
    llm = FakeListChatModel(responses=["NOT_FOUND"])

    result = answer_question("what is the CEO's salary?", FakeRetriever(), llm)

    assert not result.found
    assert result.text == NOT_FOUND_REPLY
    assert result.sources == []

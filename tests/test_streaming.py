import asyncio

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda
from langgraph.types import interrupt

from awc_agent.config import get_settings
from awc_agent.graph import build_agent_graph
from awc_agent.nodes.followup import FollowUp
from awc_agent.nodes.router import RouteSignals
from awc_agent.rag.answer import NOT_FOUND_REPLY
from awc_agent.streaming import stream_agent
from awc_agent.subgraphs.rag_agent import build_rag_graph

DOC = Document(
    id="POL-001-001",
    page_content="Bikes: 30 days.",
    metadata={"doc_id": "POL-001", "section": "1. Return windows"},
)


@pytest.fixture(autouse=True)
def guard_log(tmp_path, monkeypatch):
    monkeypatch.setenv("GUARD_LOG", str(tmp_path / "guard.jsonl"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _stream(docs_reply="unused", synth_reply="unused", action=None, **flags):
    signals = RouteSignals(
        **{
            "off_topic": False,
            "wants_action": False,
            "needs_database": False,
            "needs_documents": False,
            **flags,
        }
    )
    graph = build_agent_graph(
        followup_rewriter=RunnableLambda(lambda _: FollowUp(needs_history=False)),
        classifier=RunnableLambda(lambda _: signals),
        rag_graph=build_rag_graph(
            RunnableLambda(lambda _: [DOC]), FakeListChatModel(responses=["yes", docs_reply])
        ),
        sql_graph=RunnableLambda(lambda _: {"sql": "SELECT 1", "result": "Price\n25", "error": ""}),
        action_graph=RunnableLambda(action or (lambda _: {"answer": "done"})),
        llm=FakeListChatModel(responses=[synth_reply]),
    )

    async def collect():
        return [e async for e in stream_agent(graph, {"question": "q"}, {})]

    events = asyncio.run(collect())
    assert events[-1][0] == "state"
    text = "".join(value for kind, value in events if kind == "text")
    return [value for kind, value in events if kind == "status"], text, events[-1][1]


def test_docs_answer_is_streamed_without_the_grading():
    reply = "You have 30 days [POL-001 §1. Return windows]."

    status, text, state = _stream(docs_reply=reply, needs_documents=True)

    assert status == ["policy documents"]
    assert text and reply.startswith(text)
    assert state["answer"] == reply


def test_hybrid_streams_only_the_combined_answer():
    reply = "It costs $25 [DB] and you have 30 days [POL-001]."

    _, text, state = _stream(
        docs_reply="documents half", synth_reply=reply, needs_database=True, needs_documents=True
    )

    assert text and reply.startswith(text)
    assert state["answer"] == reply


def test_not_found_marker_is_never_shown():
    _, text, state = _stream(docs_reply="NOT_FOUND in the context", needs_documents=True)

    assert text == ""
    assert state["answer"] == NOT_FOUND_REPLY


def test_pending_approval_is_in_the_final_state():
    proposal = {"name": "create_return_request", "args": {}}

    def wait(_):
        return {"answer": interrupt({"proposal": proposal})}

    _, text, state = _stream(action=wait, wants_action=True)

    assert text == ""
    assert state["__interrupt__"][0].value["proposal"] == proposal

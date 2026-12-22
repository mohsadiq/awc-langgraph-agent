import asyncio

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from awc_agent.config import get_settings
from awc_agent.graph import REFUSAL, build_agent_graph
from awc_agent.nodes.router import RouteSignals
from awc_agent.nodes.synthesizer import SQL_DENIED
from awc_agent.rag.answer import Answer

DOC = Document(
    id="POL-001-001",
    page_content="Bikes: 30 days.",
    metadata={"doc_id": "POL-001", "section": "1. Return windows"},
)


def _signals(**flags) -> RouteSignals:
    defaults = dict(
        off_topic=False, wants_action=False, needs_database=False, needs_documents=False
    )
    return RouteSignals(**(defaults | flags))


def _run(signals: RouteSignals, sql_state: dict, llm_reply: str = "unused", question: str = "q"):
    calls: list[tuple[str, str]] = []

    async def fake_rag(inputs):
        calls.append(("rag", inputs["question"]))
        return {"docs": [DOC], "answer": Answer(text="docs answer", found=True)}

    async def fake_sql(inputs):
        calls.append(("sql", inputs["question"]))
        return sql_state

    graph = build_agent_graph(
        classifier=RunnableLambda(lambda _: signals),
        rag_graph=RunnableLambda(fake_rag),
        sql_graph=RunnableLambda(fake_sql),
        action_graph=RunnableLambda(lambda _: {"answer": "action done"}),
        llm=FakeListChatModel(responses=[llm_reply]),
    )
    return asyncio.run(graph.ainvoke({"question": question})), calls


def test_out_of_scope_skips_subgraphs():
    state, calls = _run(_signals(off_topic=True), {})

    assert calls == []
    assert state["answer"] == REFUSAL


def test_sql_permission_error_returns_safe_message():
    denied = {
        "sql": "SELECT EmailAddress ...",
        "result": "",
        "error": "ERROR: permission was denied",
    }

    state, _ = _run(_signals(needs_database=True), denied)

    assert state["answer"] == SQL_DENIED


def test_hybrid_sends_each_subgraph_its_own_sub_query():
    sql_ok = {"sql": "SELECT ...", "result": "Name | ListPrice\nRoad-150 | 3578", "error": ""}
    signals = _signals(
        needs_database=True,
        needs_documents=True,
        sql_question="Which road bike costs the most?",
        docs_query="road bike warranty",
    )

    state, calls = _run(signals, sql_ok, "combined")

    assert sorted(calls) == [
        ("rag", "road bike warranty"),
        ("sql", "Which road bike costs the most?"),
    ]
    assert state["answer"] == "combined"


def test_input_guard_blocks_before_router(tmp_path, monkeypatch):
    monkeypatch.setenv("GUARD_LOG", str(tmp_path / "guard.jsonl"))
    get_settings.cache_clear()

    state, calls = _run(_signals(needs_database=True), {}, question="DELETE FROM SalesLT.Customer")

    get_settings.cache_clear()
    assert calls == []
    assert state["blocked_rule"] == "destructive_sql"
    assert (tmp_path / "guard.jsonl").exists()

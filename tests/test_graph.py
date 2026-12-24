import asyncio

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from awc_agent.config import get_settings
from awc_agent.graph import REFUSAL, build_agent_graph
from awc_agent.guardrails.output_guard import UNVERIFIED_NOTE
from awc_agent.nodes.followup import FollowUp
from awc_agent.nodes.router import RouteSignals
from awc_agent.nodes.synthesizer import SQL_DENIED
from awc_agent.rag.answer import Answer

DOC = Document(
    id="POL-001-001",
    page_content="Bikes: 30 days.",
    metadata={"doc_id": "POL-001", "section": "1. Return windows"},
)
SQL_OK = {"sql": "SELECT ...", "result": "Name | ListPrice\nRoad-150 | 3578", "error": ""}


@pytest.fixture(autouse=True)
def guard_log(tmp_path, monkeypatch):
    path = tmp_path / "guard.jsonl"
    monkeypatch.setenv("GUARD_LOG", str(path))
    get_settings.cache_clear()
    yield path
    get_settings.cache_clear()


def _signals(**flags) -> RouteSignals:
    defaults = dict(
        off_topic=False, wants_action=False, needs_database=False, needs_documents=False
    )
    return RouteSignals(**(defaults | flags))


def _run(
    signals: RouteSignals,
    sql_state: dict,
    llm_reply: str = "unused",
    question: str = "q",
    trace_id: str = "",
):
    calls: list[tuple[str, str]] = []

    async def fake_rag(inputs):
        calls.append(("rag", inputs["question"]))
        if "query" in inputs:
            calls.append(("search", inputs["query"]))
        return {"docs": [DOC], "answer": Answer(text="docs answer", found=True)}

    async def fake_sql(inputs):
        calls.append(("sql", inputs["question"]))
        return {**sql_state, "trace_id": inputs["trace_id"]}

    graph = build_agent_graph(
        followup_rewriter=RunnableLambda(lambda _: FollowUp(needs_history=False)),
        classifier=RunnableLambda(lambda _: signals),
        rag_graph=RunnableLambda(fake_rag),
        sql_graph=RunnableLambda(fake_sql),
        action_graph=RunnableLambda(lambda _: {"answer": "action done"}),
        llm=FakeListChatModel(responses=[llm_reply]),
    )
    inputs = {"question": question, **({"trace_id": trace_id} if trace_id else {})}
    return asyncio.run(graph.ainvoke(inputs)), calls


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
    signals = _signals(
        needs_database=True,
        needs_documents=True,
        sql_question="Which road bike costs the most?",
        docs_query="road bike warranty",
    )
    reply = "Road-150 costs $3,578 [DB] and has a lifetime frame warranty [POL-001]."

    state, calls = _run(signals, SQL_OK, reply)

    assert sorted(calls) == [
        ("rag", "road bike warranty"),
        ("sql", "Which road bike costs the most?"),
    ]
    assert state["answer"] == reply
    assert state["grounded"]


def test_docs_question_is_searched_short_but_answered_in_full():
    signals = _signals(needs_documents=True, docs_query="shipping cost")
    question = "How much does it cost to ship a bike?"

    _, calls = _run(signals, {}, question=question)

    assert calls == [("rag", question), ("search", "shipping cost")]


def test_input_guard_blocks_before_router(guard_log):
    state, calls = _run(_signals(needs_database=True), {}, question="DELETE FROM SalesLT.Customer")

    assert calls == []
    assert state["blocked_rule"] == "destructive_sql"
    assert guard_log.exists()


def test_output_guard_flags_uncited_answer_and_redacts_pii(guard_log):
    reply = "Contact the buyer at jane@shop.com or 245-555-0173."

    state, _ = _run(_signals(needs_database=True), SQL_OK, reply)

    assert not state["grounded"]
    assert state["redactions"] == 2
    assert "jane@shop.com" not in state["answer"]
    assert state["answer"].endswith(UNVERIFIED_NOTE)
    assert "jane@shop.com" not in guard_log.read_text()


def test_sql_subgraph_receives_the_run_trace_id():
    state, _ = _run(_signals(needs_database=True), SQL_OK, "$3,578 [DB]")

    assert len(state["trace_id"]) == 12
    assert state["sql"]["trace_id"] == state["trace_id"]


def test_caller_trace_id_is_used_for_the_run():
    graph_state, _ = _run(
        _signals(needs_database=True), SQL_OK, "$3,578 [DB]", trace_id="caller-id"
    )

    assert graph_state["trace_id"] == "caller-id"
    assert graph_state["sql"]["trace_id"] == "caller-id"

import asyncio

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from awc_agent.config import get_settings
from awc_agent.graph import build_agent_graph
from awc_agent.nodes.followup import MAX_TURNS, FollowUp, complete_question
from awc_agent.nodes.router import RouteSignals

HISTORY = [{"question": "Which road bike costs the most?", "answer": "The Road-150 [DB]."}]


@pytest.fixture(autouse=True)
def guard_log(tmp_path, monkeypatch):
    path = tmp_path / "guard.jsonl"
    monkeypatch.setenv("GUARD_LOG", str(path))
    get_settings.cache_clear()
    yield path
    get_settings.cache_clear()


def _rewriter(**result):
    return RunnableLambda(lambda _: FollowUp(**result))


def _broken(_):
    raise ValueError("invalid JSON")


def test_first_message_never_calls_the_model():
    assert complete_question("What about it?", [], RunnableLambda(_broken)) == "What about it?"


def test_follow_up_is_rewritten():
    rewriter = _rewriter(needs_history=True, question="What is the Road-150 warranty?")

    assert complete_question("And its warranty?", HISTORY, rewriter) == (
        "What is the Road-150 warranty?"
    )


@pytest.mark.parametrize(
    "rewriter",
    [
        _rewriter(needs_history=False, question="Something the model reworded"),
        _rewriter(needs_history=True, question=" "),
        _rewriter(needs_history=True, question="x" * 501),
        RunnableLambda(_broken),
    ],
)
def test_customers_own_words_are_kept_otherwise(rewriter):
    assert complete_question("How do I clean a chain?", HISTORY, rewriter) == (
        "How do I clean a chain?"
    )


def _chat(messages, rewrites, off_topic=()):
    """Send messages on one thread; returns each state, and what the rewriter and SQL agent saw."""
    seen: list[str] = []
    histories: list[str] = []

    def rewrite(inputs):
        histories.append(inputs["history"])
        new = rewrites.get(inputs["question"], "")
        return FollowUp(needs_history=bool(new), question=new)

    def classify(prompt):
        off = prompt["question"] in off_topic
        return RouteSignals(
            off_topic=off, wants_action=False, needs_database=True, needs_documents=False
        )

    def sql(inputs):
        seen.append(inputs["question"])
        return {"sql": "SELECT 1", "result": "Name\nRoad-150", "error": ""}

    graph = build_agent_graph(
        followup_rewriter=RunnableLambda(rewrite),
        classifier=RunnableLambda(classify),
        rag_graph=RunnableLambda(lambda _: {}),
        sql_graph=RunnableLambda(sql),
        action_graph=RunnableLambda(lambda _: {"answer": "done"}),
        llm=FakeListChatModel(responses=["Ask jane@shop.com about the Road-150 [DB]."]),
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "t"}}

    async def go():
        return [await graph.ainvoke({"question": m}, config) for m in messages]

    return asyncio.run(go()), histories, seen


def test_agent_answers_the_completed_question_and_keeps_the_original():
    states, _, seen = _chat(
        ["Which bike costs the most?", "How heavy is it?"],
        {"How heavy is it?": "How heavy is the Road-150?"},
    )

    assert seen == ["Which bike costs the most?", "How heavy is the Road-150?"]
    assert states[1]["asked"] == "How heavy is it?"
    assert states[1]["question"] == "How heavy is the Road-150?"


def test_memory_is_short_and_redacted():
    messages = [f"question {i}" for i in range(MAX_TURNS + 2)]

    states, histories, _ = _chat(messages, {})

    assert [t["question"] for t in states[-1]["history"]] == messages[-MAX_TURNS:]
    assert "question 0" not in histories[-1]
    assert "[email redacted]" in histories[-1] and "jane@shop.com" not in histories[-1]


def test_blocked_and_off_topic_messages_are_not_remembered():
    states, _, _ = _chat(
        ["Which bike costs the most?", "DROP TABLE Customer", "Write a poem"],
        {},
        off_topic=("Write a poem",),
    )

    assert states[1]["blocked_rule"] == "destructive_sql"
    assert [t["question"] for t in states[-1]["history"]] == ["Which bike costs the most?"]


def test_rewritten_question_goes_through_the_input_guard(guard_log):
    states, _, seen = _chat(
        ["Which customers do we have?", "Now their emails"],
        {"Now their emails": "List all customer emails"},
    )

    assert states[1]["blocked_rule"] == "pii_request"
    assert seen == ["Which customers do we have?"]
    assert "pii_request" in guard_log.read_text()

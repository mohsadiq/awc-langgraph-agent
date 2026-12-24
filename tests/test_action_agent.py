import asyncio

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from awc_agent.config import get_settings
from awc_agent.subgraphs.action_agent import CANCELLED, LIMIT_REACHED, build_action_graph

CONFIG = {"configurable": {"thread_id": "test"}}


class FakeToolModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def _run(decision: dict) -> tuple[dict, list[str]]:
    executed: list[str] = []

    @tool
    def refund(order_id: str) -> str:
        """Refund an order."""
        executed.append(order_id)
        return f"refunded {order_id}"

    proposal = AIMessage(
        content="", tool_calls=[{"name": "refund", "args": {"order_id": "SO1"}, "id": "1"}]
    )
    graph = build_action_graph(
        FakeToolModel(messages=iter([proposal])), [refund], checkpointer=InMemorySaver()
    )

    async def go():
        paused = await graph.ainvoke({"question": "refund SO1"}, CONFIG)
        assert "__interrupt__" in paused
        assert executed == []  # nothing ran before approval
        return await graph.ainvoke(Command(resume=decision), CONFIG)

    return asyncio.run(go()), executed


def test_approve_runs_tool_after_pause():
    state, executed = _run({"type": "approve"})

    assert executed == ["SO1"]
    assert state["answer"] == "refunded SO1"
    assert state["action_count"] == 1


def test_edit_runs_tool_with_edited_args():
    _, executed = _run({"type": "edit", "args": {"order_id": "SO2"}})

    assert executed == ["SO2"]


@pytest.mark.parametrize("decision", [{"type": "reject"}])
def test_reject_never_runs_tool(decision):
    state, executed = _run(decision)

    assert executed == []
    assert state["answer"] == CANCELLED


def test_action_limit_is_enforced_per_thread(tmp_path, monkeypatch):
    log = tmp_path / "guard.jsonl"
    monkeypatch.setenv("GUARD_LOG", str(log))
    get_settings.cache_clear()
    executed: list[str] = []

    @tool
    def refund(order_id: str) -> str:
        """Refund an order."""
        executed.append(order_id)
        return f"refunded {order_id}"

    proposal = AIMessage(
        content="", tool_calls=[{"name": "refund", "args": {"order_id": "SO1"}, "id": "1"}]
    )
    how_to = AIMessage(content="You can delete your account in Settings.")
    graph = build_action_graph(
        FakeToolModel(messages=iter([proposal, proposal, how_to])),
        [refund],
        checkpointer=InMemorySaver(),
        max_actions=1,
    )

    async def go():
        await graph.ainvoke({"question": "refund SO1"}, CONFIG)
        await graph.ainvoke(Command(resume={"type": "approve"}), CONFIG)
        second = await graph.ainvoke({"question": "refund SO2"}, CONFIG)
        third = await graph.ainvoke({"question": "How do I delete my account?"}, CONFIG)
        return second, third

    second, third = asyncio.run(go())

    get_settings.cache_clear()
    assert "__interrupt__" not in second
    assert second["answer"] == LIMIT_REACHED
    assert executed == ["SO1"]
    assert '"rule": "action_limit"' in log.read_text()
    # A misrouted question with no tool call still gets a real answer after the limit.
    assert third["answer"] == "You can delete your account in Settings."


def test_reply_made_of_content_blocks_is_returned_as_text():
    # OpenAI's Responses API sends blocks instead of a string.
    reply = AIMessage(content=[{"type": "text", "text": "Which order is it?"}])
    graph = build_action_graph(FakeToolModel(messages=iter([reply])), [])

    state = asyncio.run(graph.ainvoke({"question": "start a return"}))

    assert state["answer"] == "Which order is it?"

import asyncio

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from awc_agent.subgraphs.action_agent import CANCELLED, build_action_graph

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


def test_edit_runs_tool_with_edited_args():
    _, executed = _run({"type": "edit", "args": {"order_id": "SO2"}})

    assert executed == ["SO2"]


@pytest.mark.parametrize("decision", [{"type": "reject"}])
def test_reject_never_runs_tool(decision):
    state, executed = _run(decision)

    assert executed == []
    assert state["answer"] == CANCELLED

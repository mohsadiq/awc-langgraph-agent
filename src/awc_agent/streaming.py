"""Stream an agent run to a chat UI without showing anything the output guard would remove."""

from collections.abc import AsyncIterator
from typing import Any

from awc_agent.guardrails.output_guard import StreamRedactor
from awc_agent.rag.answer import NOT_FOUND

ROUTE_STATUS = {
    "docs": "policy documents",
    "sql": "product database",
    "hybrid": "product database and policy documents",
    "action": "action planner",
}


async def stream_agent(agent, inputs: Any, config: dict) -> AsyncIterator[tuple[str, Any]]:
    """Yield ("status", source), then ("text", delta) as the answer is written, then ("state", ...).

    The state is what ainvoke returns. Its answer has passed the output guard, so callers must
    replace the streamed text with it.
    """
    state: dict[str, Any] = {}
    interrupts: dict[str, Any] = {}
    answer_node = "synthesize"
    redactor = StreamRedactor()

    async for namespace, mode, payload in agent.astream(
        inputs, config, stream_mode=["messages", "updates", "values"], subgraphs=True
    ):
        if mode == "messages":
            chunk, metadata = payload
            if metadata.get("langgraph_node") != answer_node:
                continue
            text = redactor.feed(chunk.text)
            # The model's "not found" marker is swapped for a proper reply at the end.
            if text and NOT_FOUND not in redactor.raw:
                yield "text", text
        elif namespace:
            continue
        elif mode == "values":
            state = payload
        elif "__interrupt__" in payload:
            interrupts = {"__interrupt__": payload["__interrupt__"]}
        elif route := (payload.get("router") or {}).get("route"):
            # Hybrid questions also run "generate", but only "synthesize" writes their answer.
            answer_node = "generate" if route == "docs" else "synthesize"
            if route in ROUTE_STATUS:
                yield "status", ROUTE_STATUS[route]

    yield "state", {**state, **interrupts}

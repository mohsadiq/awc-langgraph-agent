"""Chainlit chat UI for the AWC agent.

Run from the repo root: uv run chainlit run app/chainlit_app.py
"""

import chainlit as cl
from langgraph.types import Command

from awc_agent.config import get_settings
from awc_agent.observability import configure_tracing, new_trace_id, run_config
from awc_agent.streaming import stream_agent
from awc_agent.ui import AgentService, explain, footer, format_proposal, parse_edit

APPROVAL_TIMEOUT_S = 600
EXPLAIN_LINK = "How I answered"

settings = get_settings()
configure_tracing(settings)
service = AgentService(settings)


@cl.on_app_shutdown
async def shutdown() -> None:
    await service.stop()


@cl.on_chat_start
async def start() -> None:
    try:
        await service.start()
    except Exception as e:
        await cl.Message(
            f"The agent couldn't start: `{type(e).__name__}: {e}`\n\n"
            "Check `.env`, and that the sqlguard database (and Ollama, if used) is running, "
            "then restart the app."
        ).send()
        return
    cl.user_session.set("thread_id", f"ui-{cl.context.session.id}")
    await cl.Message(
        "Hi! Ask me about Adventure Works Cycles products, orders and policies, "
        "or ask me to start a return, quote a discount or escalate to a person."
    ).send()


async def ask_approval(proposal: dict) -> dict:
    res = await cl.AskActionMessage(
        content=format_proposal(proposal),
        actions=[
            cl.Action(name="approve", payload={"type": "approve"}, label="Approve"),
            cl.Action(name="edit", payload={"type": "edit"}, label="Edit"),
            cl.Action(name="reject", payload={"type": "reject"}, label="Reject"),
        ],
        timeout=APPROVAL_TIMEOUT_S,
    ).send()
    if res is None:
        await cl.Message("No decision in time, so I cancelled the request.").send()
        return {"type": "reject"}
    if res["payload"]["type"] != "edit":
        return res["payload"]

    reply = await cl.AskUserMessage(
        content="Send the new arguments as a JSON object.", timeout=APPROVAL_TIMEOUT_S
    ).send()
    decision, note = parse_edit(reply["output"] if reply else "")
    if note:
        await cl.Message(note).send()
    return decision


@cl.on_message
async def on_message(message: cl.Message) -> None:
    if service.agent is None:
        await cl.Message("The agent isn't running. Restart the app.").send()
        return

    thread_id = cl.user_session.get("thread_id")
    trace_id = new_trace_id()
    config = run_config(thread_id, trace_id, ["ui"])

    # Created before the step, so it isn't nested inside it.
    reply = cl.Message("")
    async with cl.Step(name="AWC agent", type="run") as step:
        inputs = {"question": message.content, "trace_id": trace_id}
        async for kind, value in stream_agent(service.agent, inputs, config):
            if kind == "status":
                step.name = value
                await step.update()
            elif kind == "text":
                await reply.stream_token(value)
            else:
                state = value
        step.output = f"route: {state.get('route')}"

    while state.get("__interrupt__"):
        decision = await ask_approval(state["__interrupt__"][0].value["proposal"])
        resume = run_config(thread_id, trace_id, ["ui", "resume"])
        state = await service.agent.ainvoke(Command(resume=decision), resume)

    # The element name must appear in the message text; Chainlit turns it into a link
    # that opens the explanation in the side panel.
    details = cl.Text(name=EXPLAIN_LINK, content=explain(state), display="side")
    # Replaces the streamed text with the answer that passed the output guard.
    reply.content = f"{state['answer']}\n\n---\n{footer(state)} · {EXPLAIN_LINK}"
    reply.elements = [details]
    await reply.send()

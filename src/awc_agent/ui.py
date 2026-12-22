"""Pieces of the web UI that don't depend on Chainlit, so they can be tested."""

import asyncio
import json
from typing import Any

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from awc_agent.config import Settings
from awc_agent.graph import create_agent
from awc_agent.tools.mcp_client import get_mcp_client


class AgentService:
    """Owns the MCP session and checkpointer for the lifetime of the app.

    The MCP client must be opened and closed in the same task, but the UI handles each
    message in its own task, so one background task holds both open and all chats
    share the agent it builds.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.agent = None
        self.error: Exception | None = None
        self._ready = asyncio.Event()
        self._stop = asyncio.Event()
        self._task: asyncio.Task | None = None

    async def start(self):
        if self._task is None:
            self._task = asyncio.create_task(self._run())
        await self._ready.wait()
        if self.error:
            raise self.error
        return self.agent

    async def _run(self) -> None:
        try:
            async with (
                AsyncSqliteSaver.from_conn_string(str(self.settings.checkpoint_db)) as saver,
                get_mcp_client(self.settings).session("sqlguard") as session,
            ):
                self.agent = await create_agent(session, self.settings, checkpointer=saver)
                self._ready.set()
                await self._stop.wait()
        except Exception as e:  # surfaced to the user by start()
            self.error = e
            self._ready.set()

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            await self._task


def format_proposal(proposal: dict[str, Any]) -> str:
    args = json.dumps(proposal["args"], indent=2)
    return (
        f"**Approval needed:** `{proposal['name']}`\n\n```json\n{args}\n```\n\n"
        "Nothing happens until you approve."
    )


def parse_edit(raw: str) -> tuple[dict[str, Any], str]:
    """Turn the reviewer's edited JSON into a resume decision, plus a note to show them."""
    try:
        args = json.loads(raw)
    except json.JSONDecodeError:
        return {"type": "reject"}, "That wasn't valid JSON, so I cancelled the request."
    if not isinstance(args, dict):
        return {"type": "reject"}, "Arguments must be a JSON object, so I cancelled the request."
    return {"type": "edit", "args": args}, ""


def footer(state: dict[str, Any]) -> str:
    parts = [f"route: `{state.get('route', '?')}`", f"trace: `{state.get('trace_id', '?')}`"]
    if state.get("blocked_rule"):
        parts.append(f"blocked: `{state['blocked_rule']}`")
    if state.get("grounded") is False:
        parts.append("citations: not verified")
    if state.get("redactions"):
        parts.append(f"redacted: {state['redactions']}")
    return "*" + " · ".join(parts) + "*"

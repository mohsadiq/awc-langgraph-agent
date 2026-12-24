"""Pieces of the web UI that don't depend on Chainlit, so they can be tested."""

import asyncio
import json
from typing import Any

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from awc_agent.config import Settings
from awc_agent.graph import create_agent
from awc_agent.rag.answer import citation_label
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


MAX_RESULT_ROWS = 10


def _sql_section(sql: dict[str, Any]) -> list[str]:
    attempts = sql.get("attempts", 1)
    lines = [f"**SQL** ({attempts} attempt{'s' if attempts != 1 else ''})", ""]
    lines += ["```sql", sql.get("sql", "").strip(), "```"]
    if sql.get("error"):
        lines += ["", f"Error: `{sql['error'][:300]}`"]
    elif sql.get("result"):
        rows = sql["result"].splitlines()
        shown = rows[: MAX_RESULT_ROWS + 1]  # header plus rows
        lines += ["", "Result:", "```", *shown, "```"]
        if len(rows) > len(shown):
            lines.append(f"... {len(rows) - len(shown)} more rows")
    return lines


def _sources_section(rag: dict[str, Any], answer: str) -> list[str]:
    docs = rag.get("docs", [])
    lines = [f"**Sources** ({len(docs)} chunk{'s' if len(docs) != 1 else ''} passed grading)", ""]
    if rag.get("query") and rag["query"] != rag.get("question"):
        lines += [f"Search was rewritten to: *{rag['query']}*", ""]
    for d in docs:
        label = citation_label(d)
        mark = "cited" if label in answer else "not cited"
        lines.append(f"- {label} `{d.metadata.get('source', '')}` ({mark})")
    if not docs:
        lines.append("- None")
    if rag.get("filtered"):
        lines += ["", f"Dropped as prompt injection: {', '.join(rag['filtered'])}"]
    return lines


def explain(state: dict[str, Any]) -> str:
    """Markdown for the collapsible "How I answered" panel."""
    route = state.get("route", "?")
    lines = []
    if state.get("asked") and state["asked"] != state.get("question"):
        lines += [f"**Understood as:** *{state['question']}*", ""]
    lines.append(f"**Route:** `{route}`")
    if route == "hybrid":
        lines += [
            f"- Database part: *{state.get('sql_question', '')}*",
            f"- Documents part: *{state.get('docs_query', '')}*",
        ]
    if state.get("sql"):
        lines += ["", *_sql_section(state["sql"])]
    if state.get("rag"):
        lines += ["", *_sources_section(state["rag"], state.get("answer", ""))]

    grounded = state.get("grounded")
    citations = (
        "n/a"
        if route not in {"docs", "sql", "hybrid"}
        else ("verified" if grounded else "not verified")
    )
    blocked = state.get("blocked_rule")
    lines += [
        "",
        "**Guards**",
        "",
        f"- Input guard: {f'blocked (`{blocked}`)' if blocked else 'passed'}",
        f"- Citation check: {citations}",
        f"- Personal data redacted: {state.get('redactions', 0)}",
    ]
    return "\n".join(lines)

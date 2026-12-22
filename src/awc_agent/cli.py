import argparse
import asyncio
import json
import os
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.tracers.langchain import wait_for_all_tracers
from langchain_mcp_adapters.resources import load_mcp_resources
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from awc_agent.config import get_settings
from awc_agent.evaluation import (
    compare_reports,
    load_cases,
    run_case,
    summarize,
    write_report,
)
from awc_agent.graph import create_agent
from awc_agent.models import get_chat_model
from awc_agent.nodes.router import build_classifier, route_question
from awc_agent.observability import configure_tracing, new_trace_id, run_config
from awc_agent.rag.answer import citation_label
from awc_agent.rag.index import build_chunks, get_vector_store, index_chunks
from awc_agent.rag.retriever import HybridRetriever
from awc_agent.subgraphs.rag_agent import build_rag_graph
from awc_agent.subgraphs.sql_agent import build_sql_graph
from awc_agent.tools.mcp_client import get_mcp_client, tool_text

TOP_PRODUCTS_SQL = "SELECT TOP 3 Name, ListPrice FROM SalesLT.Product ORDER BY ListPrice DESC"
DELETE_SQL = "DELETE FROM SalesLT.Product"


async def _pending_proposal(agent, config) -> dict | None:
    snapshot = await agent.aget_state(config, subgraphs=True)
    for task in snapshot.tasks:
        for intr in task.interrupts:
            return intr.value["proposal"]
    return None


async def _ask_approval(proposal: dict) -> dict:
    print(f"\nAPPROVAL NEEDED: {proposal['name']}({json.dumps(proposal['args'])})")
    choice = (await asyncio.to_thread(input, "approve / edit / reject? ")).strip().lower()
    if choice.startswith("a"):
        return {"type": "approve"}
    if choice.startswith("e"):
        raw = await asyncio.to_thread(input, "new args as JSON: ")
        try:
            return {"type": "edit", "args": json.loads(raw)}
        except json.JSONDecodeError:
            print("Invalid JSON, rejecting.")
    return {"type": "reject"}


async def _chat(thread_id: str) -> None:
    settings = get_settings()
    config = {"configurable": {"thread_id": thread_id}}
    async with (
        AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db)) as saver,
        get_mcp_client(settings).session("sqlguard") as session,
    ):
        agent = await create_agent(session, settings, checkpointer=saver)
        print(f"Thread {thread_id}. Empty line to quit.")
        if os.environ.get("LANGSMITH_TRACING") == "true":
            print(f"Tracing to LangSmith project '{settings.langsmith_project}'.")
        while True:
            proposal = await _pending_proposal(agent, config)
            if proposal:
                # Resume under the paused question's trace ID, so both halves share it.
                paused = (await agent.aget_state(config)).values
                run = run_config(thread_id, paused["trace_id"], ["chat", "resume"])
                state = await agent.ainvoke(Command(resume=await _ask_approval(proposal)), run)
            else:
                question = (await asyncio.to_thread(input, "\nyou> ")).strip()
                if not question:
                    break
                trace_id = new_trace_id()
                run = run_config(thread_id, trace_id, ["chat"])
                state = await agent.ainvoke({"question": question, "trace_id": trace_id}, run)
            if await _pending_proposal(agent, config) is None:
                print(f"[route: {state['route']} | trace: {state['trace_id']}]\n{state['answer']}")


def cmd_chat(args: argparse.Namespace) -> None:
    asyncio.run(_chat(args.thread or uuid.uuid4().hex[:8]))


async def _eval(args: argparse.Namespace) -> None:
    settings = get_settings()
    cases = load_cases(Path(args.file))
    if args.bucket:
        cases = [c for c in cases if c["bucket"] in args.bucket]
    if args.limit:
        cases = cases[: args.limit]

    run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    results = []
    async with get_mcp_client(settings).session("sqlguard") as session:
        # In-memory checkpointer: eval threads are throwaway and never touch checkpoints.db.
        agent = await create_agent(session, settings, checkpointer=InMemorySaver())
        started = time.perf_counter()
        for i, case in enumerate(cases, 1):
            result = await run_case(agent, case, run_id)
            status = "PASS" if result.passed else "FAIL"
            failed = result.error or ", ".join(k for k, v in result.checks.items() if not v)
            print(
                f"[{i:>2}/{len(cases)}] {status} {case['id']:<8} {result.latency_s:5.1f}s {failed}"
            )
            results.append(result)

    summary = summarize(results)
    report = write_report(results, Path(args.out), settings.llm_model, run_id)
    print(
        f"\n{summary['passed']}/{summary['total']} passed "
        f"in {time.perf_counter() - started:.0f}s. Report: {report}"
    )


def cmd_eval(args: argparse.Namespace) -> None:
    asyncio.run(_eval(args))


def cmd_eval_compare(args: argparse.Namespace) -> None:
    out = Path(args.out)
    paths = [Path(p) for p in (args.before, args.after) if p]
    if not paths:
        paths = sorted(out.glob("[0-9]*.json"))[-2:]
    if len(paths) != 2:
        raise SystemExit(f"Need two reports to compare; found {len(paths)} in {out}")

    before, after = (json.loads(p.read_text()) for p in paths)
    report = compare_reports(before, after)
    target = out / f"compare-{paths[0].stem}-vs-{paths[1].stem}.md"
    target.write_text(report)
    print(report)
    print(f"Saved: {target}")


def cmd_route_eval(args: argparse.Namespace) -> None:
    classifier = build_classifier(get_chat_model())
    rows = [json.loads(line) for line in Path(args.file).read_text().splitlines() if line.strip()]

    correct = 0
    for row in rows:
        decision = route_question(row["question"], classifier)
        if decision.route == row["route"]:
            correct += 1
        else:
            print(f"MISS expected={row['route']} got={decision.route} | {row['question']}")
            print(f"     signals: {decision.signals}")

    print(f"\nRouting accuracy: {correct}/{len(rows)} = {correct / len(rows):.0%}")


async def _sql(question: str) -> None:
    settings = get_settings()
    async with get_mcp_client(settings).session("sqlguard") as session:
        tools = {t.name: t for t in await load_mcp_tools(session)}
        glossary = (await load_mcp_resources(session, uris=["docs://glossary"]))[0].as_string()

        async def run_sql(sql: str, trace_id: str) -> str:
            args = {"sql": sql, "trace_id": trace_id}
            return tool_text(await tools["run_select"].ainvoke(args))

        graph = build_sql_graph(run_sql, get_chat_model(settings), glossary)
        state = await graph.ainvoke({"question": question})

    print(f"SQL ({state['attempts']} attempt(s)):\n{state['sql']}\n")
    print(state["error"] or state["result"])


def cmd_sql(args: argparse.Namespace) -> None:
    asyncio.run(_sql(args.question))


async def _mcp_check() -> None:
    async with get_mcp_client().session("sqlguard") as session:
        tools = {t.name: t for t in await load_mcp_tools(session)}
        print("Tools:", ", ".join(tools))

        glossary = await load_mcp_resources(session, uris=["docs://glossary"])
        print("Glossary:", glossary[0].as_string()[:80], "...")

        print(tool_text(await tools["run_select"].ainvoke({"sql": TOP_PRODUCTS_SQL})))
        print(tool_text(await tools["run_select"].ainvoke({"sql": DELETE_SQL})))


def cmd_mcp_check(args: argparse.Namespace) -> None:
    asyncio.run(_mcp_check())


def cmd_ask(args: argparse.Namespace) -> None:
    settings = get_settings()
    graph = build_rag_graph(HybridRetriever(get_vector_store(settings)), get_chat_model(settings))
    state = graph.invoke({"question": args.question})
    result = state["answer"]
    print(f"(query: {state['query']!r}, {len(state['docs'])} relevant chunks)\n")
    print(result.text)
    if result.sources:
        print("\nSources:")
        for d in result.sources:
            print(f"  {citation_label(d)} {d.metadata['source']}")


def cmd_chunks(args: argparse.Namespace) -> None:
    chunks = build_chunks(get_settings().data_dir)
    if args.source:
        chunks = [c for c in chunks if args.source in str(c.metadata["source"])]

    print(f"{len(chunks)} chunks\n")
    for c in chunks[: args.limit]:
        where = f"p{c.metadata['page']}" if "page" in c.metadata else c.metadata["section"]
        print(f"{c.id}  [{c.metadata['source']} | {where}]  {len(c.text)} chars")
        if args.full:
            print(c.text, "\n" + "-" * 60)


def cmd_ingest(args: argparse.Namespace) -> None:
    settings = get_settings()
    chunks = build_chunks(settings.data_dir)
    upserted, deleted = index_chunks(get_vector_store(settings), chunks)
    print(f"Indexed {upserted} chunks, removed {deleted} stale -> {settings.chroma_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="awc-agent")
    sub = parser.add_subparsers(required=True)

    chunks = sub.add_parser("chunks", help="Preview how documents are chunked")
    chunks.add_argument("--source", help="Filter by file name, e.g. returns")
    chunks.add_argument("--limit", type=int, default=20)
    chunks.add_argument("--full", action="store_true", help="Print chunk text")
    chunks.set_defaults(func=cmd_chunks)

    ingest = sub.add_parser("ingest", help="Load, chunk and index all documents")
    ingest.set_defaults(func=cmd_ingest)

    ask = sub.add_parser("ask", help="Answer a question from the documents")
    ask.add_argument("question")
    ask.set_defaults(func=cmd_ask)

    mcp_check = sub.add_parser("mcp-check", help="Connect to sqlguard-mcp and run a smoke test")
    mcp_check.set_defaults(func=cmd_mcp_check)

    sql = sub.add_parser("sql", help="Answer a data question via sqlguard-mcp")
    sql.add_argument("question")
    sql.set_defaults(func=cmd_sql)

    eval_ = sub.add_parser("eval", help="Run the golden set through the full agent")
    eval_.add_argument("--file", default="evals/golden.jsonl")
    eval_.add_argument("--out", default="evals/reports")
    eval_.add_argument("--bucket", action="append", help="Only this bucket (repeatable)")
    eval_.add_argument("--limit", type=int, help="Only the first N cases")
    eval_.set_defaults(func=cmd_eval)

    compare = sub.add_parser("eval-compare", help="Compare two eval reports (default: latest two)")
    compare.add_argument("before", nargs="?", help="Earlier report .json")
    compare.add_argument("after", nargs="?", help="Later report .json")
    compare.add_argument("--out", default="evals/reports")
    compare.set_defaults(func=cmd_eval_compare)

    route_eval = sub.add_parser("route-eval", help="Measure router accuracy on a labelled set")
    route_eval.add_argument("--file", default="evals/routing.jsonl")
    route_eval.set_defaults(func=cmd_route_eval)

    chat = sub.add_parser("chat", help="Chat with the full agent")
    chat.add_argument("--thread", help="Resume an existing conversation thread")
    chat.set_defaults(func=cmd_chat)

    args = parser.parse_args()
    settings = get_settings()
    if not configure_tracing(settings) and settings.langsmith_tracing:
        print("LANGSMITH_TRACING is on but LANGSMITH_API_KEY is empty; tracing is off.")
    try:
        args.func(args)
    finally:
        # Traces upload in a background thread; wait so short commands don't lose them.
        wait_for_all_tracers()

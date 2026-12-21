import argparse
import asyncio

from langchain_mcp_adapters.resources import load_mcp_resources
from langchain_mcp_adapters.tools import load_mcp_tools

from awc_agent.config import get_settings
from awc_agent.models import get_chat_model
from awc_agent.rag.answer import citation_label
from awc_agent.rag.index import build_chunks, get_vector_store, index_chunks
from awc_agent.rag.retriever import HybridRetriever
from awc_agent.subgraphs.rag_agent import build_rag_graph
from awc_agent.subgraphs.sql_agent import build_sql_graph
from awc_agent.tools.mcp_client import get_mcp_client, tool_text

TOP_PRODUCTS_SQL = "SELECT TOP 3 Name, ListPrice FROM SalesLT.Product ORDER BY ListPrice DESC"
DELETE_SQL = "DELETE FROM SalesLT.Product"


async def _sql(question: str) -> None:
    settings = get_settings()
    async with get_mcp_client(settings).session("sqlguard") as session:
        tools = {t.name: t for t in await load_mcp_tools(session)}
        glossary = (await load_mcp_resources(session, uris=["docs://glossary"]))[0].as_string()

        async def run_sql(sql: str) -> str:
            return tool_text(await tools["run_select"].ainvoke({"sql": sql}))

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

    args = parser.parse_args()
    args.func(args)

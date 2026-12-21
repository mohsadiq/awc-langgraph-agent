import argparse

from awc_agent.config import get_settings
from awc_agent.rag.index import build_chunks, get_vector_store, index_chunks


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

    args = parser.parse_args()
    args.func(args)

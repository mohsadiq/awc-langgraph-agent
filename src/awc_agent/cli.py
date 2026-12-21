import argparse
from pathlib import Path

from awc_agent.rag.chunking import chunk_documents
from awc_agent.rag.loaders import load_markdown_dir, load_pdf_dir

DATA = Path("data")


def cmd_chunks(args: argparse.Namespace) -> None:
    docs = load_markdown_dir(DATA / "docs") + load_pdf_dir(DATA / "pdfs")
    chunks = chunk_documents(docs)
    if args.source:
        chunks = [c for c in chunks if args.source in str(c.metadata["source"])]

    print(f"{len(chunks)} chunks\n")
    for c in chunks[: args.limit]:
        where = f"p{c.metadata['page']}" if "page" in c.metadata else c.metadata["section"]
        print(f"{c.id}  [{c.metadata['source']} | {where}]  {len(c.text)} chars")
        if args.full:
            print(c.text, "\n" + "-" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(prog="awc-agent")
    sub = parser.add_subparsers(required=True)

    chunks = sub.add_parser("chunks", help="Preview how documents are chunked")
    chunks.add_argument("--source", help="Filter by file name, e.g. returns")
    chunks.add_argument("--limit", type=int, default=20)
    chunks.add_argument("--full", action="store_true", help="Print chunk text")
    chunks.set_defaults(func=cmd_chunks)

    args = parser.parse_args()
    args.func(args)

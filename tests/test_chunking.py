from pathlib import Path

from awc_agent.rag.chunking import chunk_documents
from awc_agent.rag.loaders import RawDoc, load_markdown_dir, load_pdf_dir

DATA = Path(__file__).parents[1] / "data"


def _doc(text: str) -> RawDoc:
    return RawDoc(text=text, metadata={"doc_id": "POL-999", "title": "Test Policy"})


def test_splits_markdown_on_h2_and_adds_header():
    chunks = chunk_documents(
        [_doc("# Test Policy\n\nIntro.\n\n## Returns\n\n30 days.\n\n## Fees\n\n$5.")]
    )

    assert [c.metadata["section"] for c in chunks] == ["", "Returns", "Fees"]
    assert chunks[1].text == "Test Policy > Returns\n\n30 days."
    assert [c.id for c in chunks] == ["POL-999-000", "POL-999-001", "POL-999-002"]


def test_long_section_is_split_on_paragraphs():
    body = "\n\n".join(["x" * 100] * 3)

    chunks = chunk_documents([_doc(f"## Long\n\n{body}")], max_chars=250)

    assert len(chunks) == 2
    assert all(c.metadata["section"] == "Long" for c in chunks)


def test_real_corpus_chunks_are_unique_and_stable():
    docs = load_markdown_dir(DATA / "docs") + load_pdf_dir(DATA / "pdfs")

    first = chunk_documents(docs)
    second = chunk_documents(docs)

    ids = [c.id for c in first]
    assert len(ids) == len(set(ids))
    assert ids == [c.id for c in second]
    assert all({"doc_id", "doc_type", "source"} <= c.metadata.keys() for c in first)

from pathlib import Path

from awc_agent.rag.loaders import load_markdown, load_markdown_dir

DOCS = Path(__file__).parents[1] / "data" / "docs"


def test_load_markdown_parses_front_matter(tmp_path):
    md = tmp_path / "policy.md"
    md.write_text(
        "---\n"
        "doc_id: POL-999\n"
        "effective_date: 2025-01-01\n"
        "applies_to: [Bikes, Clothing]\n"
        "---\n"
        "# Title\n\nBody text.\n"
    )

    doc = load_markdown(md)

    assert doc.metadata["doc_id"] == "POL-999"
    assert doc.metadata["effective_date"] == "2025-01-01"
    assert doc.metadata["applies_to"] == "Bikes, Clothing"
    assert doc.metadata["source"] == "policy.md"
    assert doc.text.startswith("# Title")
    assert "---" not in doc.text


def test_all_repo_docs_have_doc_id():
    docs = load_markdown_dir(DOCS)

    assert len(docs) == 8
    assert all("doc_id" in d.metadata for d in docs)

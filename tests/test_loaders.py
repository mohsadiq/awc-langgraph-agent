from pathlib import Path

from awc_agent.rag.loaders import load_markdown, load_markdown_dir, load_pdf, load_pdf_dir

DOCS = Path(__file__).parents[1] / "data" / "docs"
PDFS = Path(__file__).parents[1] / "data" / "pdfs"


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


def test_pdf_pages_have_metadata_and_no_footer():
    pages = load_pdf(PDFS / "product-catalog-2025.pdf")

    assert pages[0].metadata["doc_id"] == "CAT-2025"
    assert pages[0].metadata["doc_type"] == "catalog"
    assert [p.metadata["page"] for p in pages] == list(range(1, len(pages) + 1))
    assert all("Synthetic document" not in p.text for p in pages)


def test_pdf_tables_keep_rows_together():
    text = "\n".join(p.text for p in load_pdf(PDFS / "product-catalog-2025.pdf"))

    row = next(line for line in text.splitlines() if "Mountain-200 Black" in line)
    assert "$2,294" in row


def test_all_repo_pdfs_load():
    pages = load_pdf_dir(PDFS)

    assert {p.metadata["source"] for p in pages} == {
        "bike-owners-manual.pdf",
        "product-catalog-2025.pdf",
        "service-center-price-list.pdf",
        "wholesale-partner-guide.pdf",
    }

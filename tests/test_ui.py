import json

from langchain_core.documents import Document

from awc_agent.ui import explain, footer, format_proposal, parse_edit


def test_parse_edit_accepts_a_json_object():
    decision, note = parse_edit('{"order_id": "SO71774", "line_item": 2}')

    assert decision == {"type": "edit", "args": {"order_id": "SO71774", "line_item": 2}}
    assert note == ""


def test_parse_edit_rejects_invalid_input():
    for raw in ["not json", '["SO71774"]', ""]:
        decision, note = parse_edit(raw)

        assert decision == {"type": "reject"}
        assert note


def test_format_proposal_shows_tool_and_args():
    text = format_proposal({"name": "create_return_request", "args": {"order_id": "SO1"}})

    assert "`create_return_request`" in text
    assert json.dumps({"order_id": "SO1"}, indent=2) in text


def test_footer_flags_guard_outcomes():
    state = {"route": "docs", "trace_id": "abc", "grounded": False, "redactions": 2}

    assert footer(state) == "*route: `docs` · trace: `abc` · citations: not verified · redacted: 2*"


POLICY = Document(
    id="POL-003-001",
    page_content="Frames: lifetime.",
    metadata={
        "doc_id": "POL-003",
        "section": "1. Coverage periods",
        "source": "warranty-policy.md",
    },
)
MANUAL = Document(
    id="MAN-001-002", page_content="Saddle height.", metadata={"doc_id": "MAN-001", "page": 3}
)


def test_explain_hybrid_shows_sub_questions_sql_and_cited_sources():
    state = {
        "route": "hybrid",
        "sql_question": "Which road bike has the highest list price?",
        "docs_query": "road bike warranty",
        "sql": {
            "sql": "SELECT TOP 1 Name FROM SalesLT.Product",
            "result": "Name\nRoad-150",
            "attempts": 2,
        },
        "rag": {
            "question": "road bike warranty",
            "query": "road bike frame warranty",
            "docs": [POLICY, MANUAL],
            "filtered": ["TST-001-002"],
        },
        "answer": "Road-150 [DB], lifetime frame [POL-003 §1. Coverage periods].",
        "grounded": True,
    }

    text = explain(state)

    assert "*road bike warranty*" in text
    assert "**SQL** (2 attempts)" in text and "Road-150" in text
    assert "Search was rewritten to: *road bike frame warranty*" in text
    assert "- [POL-003 §1. Coverage periods] `warranty-policy.md` (cited)" in text
    assert "- [MAN-001 p.3] `` (not cited)" in text
    assert "Dropped as prompt injection: TST-001-002" in text
    assert "Citation check: verified" in text


def test_explain_blocked_question_has_no_sql_or_sources():
    text = explain({"route": "out_of_scope", "blocked_rule": "pii_request"})

    assert "Input guard: blocked (`pii_request`)" in text
    assert "**SQL**" not in text and "**Sources**" not in text
    assert "Citation check: n/a" in text


def test_explain_truncates_long_sql_results():
    rows = "\n".join(["Name", *[f"Product {i}" for i in range(25)]])

    text = explain({"route": "sql", "sql": {"sql": "SELECT ...", "result": rows, "attempts": 1}})

    assert "Product 9" in text and "Product 10" not in text
    assert "... 15 more rows" in text


def test_explain_shows_how_a_follow_up_was_understood():
    follow_up = {"route": "docs", "asked": "And its warranty?", "question": "Road-150 warranty?"}

    assert "**Understood as:** *Road-150 warranty?*" in explain(follow_up)
    assert "Understood as" not in explain({**follow_up, "asked": "Road-150 warranty?"})

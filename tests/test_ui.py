import json

from awc_agent.ui import footer, format_proposal, parse_edit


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

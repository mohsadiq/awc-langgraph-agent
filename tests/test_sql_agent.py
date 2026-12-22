import asyncio

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from awc_agent.subgraphs.sql_agent import build_sql_graph, category_notes, extract_sql

BAD_SQL = "SELECT TOP 5 Nme FROM SalesLT.Product"
GOOD_SQL = "SELECT TOP 5 Name FROM SalesLT.Product"


class FakeRunSql:
    def __init__(self, outputs: list[str]):
        self.outputs, self.calls, self.trace_ids = outputs, [], []

    async def __call__(self, sql: str, trace_id: str) -> str:
        self.calls.append(sql)
        self.trace_ids.append(trace_id)
        return self.outputs[len(self.calls) - 1]


def _run(run_sql: FakeRunSql, responses: list[str]) -> dict:
    graph = build_sql_graph(run_sql, FakeListChatModel(responses=responses), glossary="")
    inputs = {"question": "top 5 products by price", "trace_id": "run-42"}
    return asyncio.run(graph.ainvoke(inputs))


def test_extract_sql_strips_code_fences():
    assert extract_sql("```sql\nSELECT TOP 1 Name FROM SalesLT.Product;\n```") == (
        "SELECT TOP 1 Name FROM SalesLT.Product"
    )


def test_repairs_query_after_error():
    run_sql = FakeRunSql(["ERROR: Invalid column name 'Nme'", "Name\nRoad-150 Red"])

    state = _run(run_sql, [BAD_SQL, GOOD_SQL])

    assert run_sql.calls[-1] == GOOD_SQL
    assert run_sql.calls[-1] == "SELECT TOP 5 Name FROM SalesLT.Product"
    assert state["result"] == "Name\nRoad-150 Red"
    assert state["error"] == ""
    assert state["attempts"] == 2


def test_gives_up_after_max_retries():
    run_sql = FakeRunSql(["REJECTED: Only SELECT queries are allowed"] * 3)
    attempts = ["DELETE FROM SalesLT.Product", "DROP TABLE SalesLT.Product", "TRUNCATE TABLE x"]

    state = _run(run_sql, attempts)

    assert len(run_sql.calls) == 3
    assert state["error"].startswith("REJECTED")


def test_repeated_query_stops_retrying():
    error = "REJECTED: Could not parse SQL. \x1b[4mTOP\x1b[0m 1"
    run_sql = FakeRunSql([error] * 3)
    bad = "SELECT Name FROM SalesLT.Product TOP 1"

    state = _run(run_sql, [bad, bad.lower() + "  "])

    assert run_sql.calls == [bad]
    assert state["error"] == "REJECTED: Could not parse SQL. TOP 1"
    assert state["attempts"] == 2


def test_permission_denied_is_not_retried():
    denied = "ERROR: The SELECT permission was denied on the column 'EmailAddress'"
    run_sql = FakeRunSql([denied])

    state = _run(run_sql, ["SELECT TOP 5 EmailAddress FROM SalesLT.Customer"])

    assert len(run_sql.calls) == 1
    assert state["error"] == denied


def test_trace_id_is_sent_with_every_attempt():
    run_sql = FakeRunSql(["ERROR: Invalid column name 'Nme'", "Name\nRoad-150 Red"])

    _run(run_sql, [BAD_SQL, GOOD_SQL])

    assert run_sql.trace_ids == ["run-42", "run-42"]


def test_category_notes_group_subcategories_by_parent():
    table = (
        "Parent | Category\nBikes | Mountain Bikes\nBikes | Road Bikes\nComponents | Road Frames"
    )

    notes = category_notes(table)

    assert "subcategory: 'Mountain Bikes', 'Road Bikes', 'Road Frames'." in notes
    assert "'Bikes', 'Components' are parent categories only" in notes
    assert category_notes("ERROR: something failed") == ""

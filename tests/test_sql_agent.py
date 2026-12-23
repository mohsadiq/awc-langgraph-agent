import asyncio

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from awc_agent.subgraphs.sql_agent import (
    build_sql_graph,
    category_notes,
    extract_sql,
    parse_categories,
)

BAD_SQL = "SELECT TOP 5 Nme FROM SalesLT.Product"
GOOD_SQL = "SELECT TOP 5 Name FROM SalesLT.Product"


class FakeRunSql:
    def __init__(self, outputs: list[str]):
        self.outputs, self.calls, self.trace_ids = outputs, [], []

    async def __call__(self, sql: str, trace_id: str) -> str:
        self.calls.append(sql)
        self.trace_ids.append(trace_id)
        return self.outputs[len(self.calls) - 1]


def _run(run_sql: FakeRunSql, responses: list[str], **options) -> dict:
    llm = FakeListChatModel(responses=responses)
    graph = build_sql_graph(run_sql, llm, glossary="", **options)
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


VEST_SQL = "SELECT TOP 1 ListPrice FROM SalesLT.Product WHERE Name = 'Classic Vest'"
VEST_LIKE = "SELECT TOP 1 ListPrice FROM SalesLT.Product WHERE Name LIKE 'Classic Vest%'"


def test_retries_with_real_names_when_a_product_name_matches_nothing():
    run_sql = FakeRunSql(["ListPrice\n(no rows)", "ListPrice\n63.5000"])

    state = _run(run_sql, [VEST_SQL, VEST_LIKE], products=["Classic Vest, S", "Chain"])

    assert run_sql.calls == [VEST_SQL, VEST_LIKE]
    assert state["result"] == "ListPrice\n63.5000"


def test_empty_result_is_kept_when_names_are_not_the_problem():
    run_sql = FakeRunSql(["n\n0"])
    sql = "SELECT COUNT(*) AS n FROM SalesLT.ProductCategory pc WHERE pc.Name = 'Vests'"

    state = _run(run_sql, [sql], products=["Classic Vest, S"], categories={"Vests"})

    assert run_sql.calls == [sql]
    assert state["result"] == "n\n0"


def test_trace_id_is_sent_with_every_attempt():
    run_sql = FakeRunSql(["ERROR: Invalid column name 'Nme'", "Name\nRoad-150 Red"])

    _run(run_sql, [BAD_SQL, GOOD_SQL])

    assert run_sql.trace_ids == ["run-42", "run-42"]


def test_category_notes_group_subcategories_by_parent():
    table = (
        "Parent | Category\nBikes | Mountain Bikes\nBikes | Road Bikes\nComponents | Road Frames"
    )

    notes = category_notes(parse_categories(table))

    assert "subcategory: 'Mountain Bikes', 'Road Bikes', 'Road Frames'." in notes
    assert "'Bikes', 'Components' are parent categories only" in notes
    assert category_notes(parse_categories("ERROR: something failed")) == ""

import re
from collections.abc import Awaitable, Callable
from typing import TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from awc_agent.subgraphs.product_names import is_empty, name_hint

# (sql, trace_id) -> tool output
RunSql = Callable[[str, str], Awaitable[str]]

ERROR_PREFIXES = ("ERROR:", "REJECTED:")
FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
# Terminal colour/underline codes that sqlglot puts in parse errors.
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
NON_RETRYABLE = ("permission was denied",)

SQL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You write ONE T-SQL SELECT for SQL Server (AdventureWorksLT) "
            "that answers the question.\n\n"
            "Schema notes:\n{glossary}\n\n"
            "Rules:\n"
            "- One SELECT only, with TOP, and schema-qualified tables (SalesLT.Product).\n"
            "- Never select EmailAddress, Phone, PasswordHash or PasswordSalt.\n"
            "- Price, cheapest and most expensive always mean ListPrice. Use StandardCost "
            "only when asked about cost or margin.\n"
            "- Only filter by category when the question names a product type.\n"
            "- To count customers, use COUNT(CustomerID), not COUNT(*).\n"
            "- Reply with only the SQL, no explanation.",
        ),
        ("human", "{question}{feedback}"),
    ]
)


class SqlState(TypedDict, total=False):
    question: str
    trace_id: str
    sql: str
    result: str
    error: str
    hint: str
    attempts: int
    tried: list[str]
    repeated: bool


CATEGORY_SQL = (
    "SELECT TOP 100 parent.Name AS Parent, pc.Name AS Category "
    "FROM SalesLT.ProductCategory pc "
    "JOIN SalesLT.ProductCategory parent ON parent.ProductCategoryID = pc.ParentProductCategoryID "
    "ORDER BY parent.Name, pc.Name"
)


def parse_categories(table: str) -> dict[str, list[str]]:
    """Group the 'Parent | Category' rows from CATEGORY_SQL by parent."""
    groups: dict[str, list[str]] = {}
    for line in table.splitlines()[1:]:
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 2 and all(parts):
            groups.setdefault(parts[0], []).append(parts[1])
    return groups


def category_notes(groups: dict[str, list[str]]) -> str:
    if not groups:
        return ""
    names = ", ".join(f"'{n}'" for subs in groups.values() for n in subs)
    parents = ", ".join(f"'{p}'" for p in groups)
    return (
        "Product categories:\n"
        f"- Every product belongs to exactly one subcategory: {names}.\n"
        f"- {parents} are parent categories only; no product is linked to them directly.\n"
        "- Filter by product type through the subcategory, e.g. "
        "JOIN SalesLT.ProductCategory pc ON pc.ProductCategoryID = p.ProductCategoryID "
        "WHERE pc.Name = 'Road Bikes'. Never filter Product.Name for a type and never guess IDs.\n"
        "- For revenue per parent category, also join ProductCategory to itself on "
        "ParentProductCategoryID."
    )


def _normalize(sql: str) -> str:
    return " ".join(sql.lower().split())


def _is_retryable(error: str) -> bool:
    return not any(marker in error.lower() for marker in NON_RETRYABLE)


def extract_sql(text: str) -> str:
    match = FENCE_RE.search(text)
    return (match.group(1) if match else text).strip().rstrip(";")


def build_sql_graph(
    run_sql: RunSql,
    llm: BaseChatModel,
    glossary: str,
    max_retries: int = 2,
    products: list[str] | None = None,
    categories: set[str] | None = None,
):
    writer = SQL_PROMPT | llm | StrOutputParser()

    async def write_sql(state: SqlState) -> SqlState:
        feedback = ""
        if state.get("error"):
            feedback = (
                f"\n\nYour previous query:\n{state['sql']}\n"
                f"failed with:\n{state['error']}\n"
                "Write a different, corrected query. Do not repeat the same query."
            )
        elif state.get("hint"):
            feedback = (
                f"\n\nYour previous query:\n{state['sql']}\nfound nothing.\n{state['hint']}\n"
                "Write a corrected query."
            )
        text = await writer.ainvoke(
            {"glossary": glossary, "question": state["question"], "feedback": feedback}
        )
        sql = extract_sql(text)
        tried = state.get("tried", [])
        return {
            "sql": sql,
            "attempts": state.get("attempts", 0) + 1,
            "tried": [*tried, _normalize(sql)],
            "repeated": _normalize(sql) in tried,
        }

    async def execute(state: SqlState) -> SqlState:
        output = await run_sql(state["sql"], state.get("trace_id", ""))
        if output.startswith(ERROR_PREFIXES):
            return {"error": ANSI_RE.sub("", output), "result": "", "hint": ""}
        hint = name_hint(state["sql"], products or [], categories or set())
        return {"error": "", "result": output, "hint": hint if is_empty(output) else ""}

    def after_write(state: SqlState) -> str:
        # A repeated query would fail the same way, so stop and keep the last error.
        return END if state.get("repeated") else "run_sql"

    def after_run(state: SqlState) -> str:
        failed = state["hint"] or (state["error"] and _is_retryable(state["error"]))
        if failed and state["attempts"] <= max_retries:
            return "write_sql"
        return END

    graph = StateGraph(SqlState)
    graph.add_node("write_sql", write_sql)
    graph.add_node("run_sql", execute)
    graph.add_edge(START, "write_sql")
    graph.add_conditional_edges("write_sql", after_write, ["run_sql", END])
    graph.add_conditional_edges("run_sql", after_run, ["write_sql", END])
    return graph.compile()

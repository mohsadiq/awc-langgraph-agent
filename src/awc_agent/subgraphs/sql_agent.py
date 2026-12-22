import re
from collections.abc import Awaitable, Callable
from typing import TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

# (sql, trace_id) -> tool output
RunSql = Callable[[str, str], Awaitable[str]]

ERROR_PREFIXES = ("ERROR:", "REJECTED:")
FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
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
    attempts: int


def _is_retryable(error: str) -> bool:
    return not any(marker in error.lower() for marker in NON_RETRYABLE)


def extract_sql(text: str) -> str:
    match = FENCE_RE.search(text)
    return (match.group(1) if match else text).strip().rstrip(";")


def build_sql_graph(run_sql: RunSql, llm: BaseChatModel, glossary: str, max_retries: int = 2):
    writer = SQL_PROMPT | llm | StrOutputParser()

    async def write_sql(state: SqlState) -> SqlState:
        feedback = ""
        if state.get("error"):
            feedback = (
                f"\n\nYour previous query:\n{state['sql']}\n"
                f"failed with:\n{state['error']}\nWrite a corrected query."
            )
        text = await writer.ainvoke(
            {"glossary": glossary, "question": state["question"], "feedback": feedback}
        )
        return {"sql": extract_sql(text), "attempts": state.get("attempts", 0) + 1}

    async def execute(state: SqlState) -> SqlState:
        output = await run_sql(state["sql"], state.get("trace_id", ""))
        if output.startswith(ERROR_PREFIXES):
            return {"error": output, "result": ""}
        return {"error": "", "result": output}

    def after_run(state: SqlState) -> str:
        if state["error"] and state["attempts"] <= max_retries and _is_retryable(state["error"]):
            return "write_sql"
        return END

    graph = StateGraph(SqlState)
    graph.add_node("write_sql", write_sql)
    graph.add_node("run_sql", execute)
    graph.add_edge(START, "write_sql")
    graph.add_edge("write_sql", "run_sql")
    graph.add_conditional_edges("run_sql", after_run, ["write_sql", END])
    return graph.compile()

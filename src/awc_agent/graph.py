from typing import TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_mcp_adapters.resources import load_mcp_resources
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.graph import END, START, StateGraph
from mcp import ClientSession

from awc_agent.config import Settings, get_settings
from awc_agent.guardrails.input_guard import (
    BLOCKED_REPLY,
    GuardResult,
    check_input,
    log_block,
)
from awc_agent.guardrails.output_guard import (
    UNVERIFIED_NOTE,
    is_grounded,
    redact_pii,
    unsupported_numbers,
)
from awc_agent.models import get_chat_model
from awc_agent.nodes.followup import (
    Turn,
    build_followup_rewriter,
    complete_question,
    remember,
)
from awc_agent.nodes.router import RouteName, build_classifier, route_question
from awc_agent.nodes.synthesizer import SQL_DENIED, SQL_FAILED, synthesize_answer
from awc_agent.observability import new_trace_id
from awc_agent.rag.answer import NOT_FOUND_REPLY
from awc_agent.rag.index import get_vector_store
from awc_agent.rag.retriever import HybridRetriever
from awc_agent.subgraphs.action_agent import build_action_graph
from awc_agent.subgraphs.product_names import load_product_names
from awc_agent.subgraphs.rag_agent import RagState, build_rag_graph
from awc_agent.subgraphs.sql_agent import (
    CATEGORY_SQL,
    SqlState,
    build_sql_graph,
    category_notes,
    parse_categories,
)
from awc_agent.tools.actions import ACTION_TOOLS
from awc_agent.tools.mcp_client import tool_text

REFUSAL = "Sorry, I can only help with Adventure Works Cycles products, orders and policies."

GROUNDED_ROUTES = {"docs", "sql", "hybrid"}
FIXED_REPLIES = {NOT_FOUND_REPLY, SQL_DENIED, SQL_FAILED}

ROUTE_TARGETS: dict[RouteName, list[str]] = {
    "docs": ["rag_agent"],
    "sql": ["sql_agent"],
    "hybrid": ["rag_agent", "sql_agent"],
    "action": ["action"],
    "out_of_scope": ["refuse"],
}


class AgentState(TypedDict, total=False):
    question: str  # what the agent answers; a follow-up is completed first
    asked: str  # the customer's own words
    history: list[Turn]
    trace_id: str
    route: RouteName
    sql_question: str
    docs_query: str
    rag: RagState
    sql: SqlState
    answer: str
    blocked_rule: str
    grounded: bool
    redactions: int
    action_count: int


def _blocked(question: str, result: GuardResult) -> AgentState:
    log_block(question, result.rule)
    return {"route": "out_of_scope", "blocked_rule": result.rule, "answer": BLOCKED_REPLY}


def build_agent_graph(
    followup_rewriter: Runnable,
    classifier: Runnable,
    rag_graph: Runnable,
    sql_graph: Runnable,
    action_graph: Runnable,
    llm: BaseChatModel,
    checkpointer=None,
):
    def input_guard(state: AgentState) -> AgentState:
        # Callers pass a fresh ID per question (see observability.run_config) so the same
        # ID appears in LangSmith and the sqlguard audit log. Generate one if they don't.
        trace_id = state.get("trace_id") or new_trace_id()
        seen = {"trace_id": trace_id, "asked": state["question"]}
        result = check_input(state["question"])
        if result.blocked:
            return {**seen, **_blocked(state["question"], result)}
        return {**seen, "blocked_rule": ""}

    def follow_up(state: AgentState) -> AgentState:
        question = complete_question(state["asked"], state.get("history"), followup_rewriter)
        # Harmless messages can add up to a request the guard would have blocked.
        result = check_input(question)
        if result.blocked:
            return {"question": question, **_blocked(question, result)}
        return {"question": question}

    def router(state: AgentState) -> AgentState:
        decision = route_question(state["question"], classifier)
        s = decision.signals
        return {
            "route": decision.route,
            "sql_question": (s and s.sql_question) or state["question"],
            "docs_query": (s and s.docs_query) or state["question"],
            "rag": None,
            "sql": None,
        }

    async def rag_agent(state: AgentState) -> AgentState:
        if state["route"] == "hybrid":
            # Leave out the database part: the grader rejects chunks that answer only half.
            return {"rag": await rag_graph.ainvoke({"question": state["docs_query"]})}
        # The short query finds better chunks, but drops details, such as "a bike" from a
        # shipping question. So search with it, then grade and answer with the full question.
        inputs = {"question": state["question"], "query": state["docs_query"]}
        return {"rag": await rag_graph.ainvoke(inputs)}

    async def sql_agent(state: AgentState) -> AgentState:
        inputs = {"question": state["sql_question"], "trace_id": state["trace_id"]}
        return {"sql": await sql_graph.ainvoke(inputs)}

    async def synthesize(state: AgentState) -> AgentState:
        answer = await synthesize_answer(state["question"], state.get("rag"), state.get("sql"), llm)
        return {"answer": answer}

    def refuse(state: AgentState) -> AgentState:
        return {"answer": REFUSAL}

    def output_guard(state: AgentState) -> AgentState:
        answer = state["answer"]
        grounded = True
        if state["route"] in GROUNDED_ROUTES and answer not in FIXED_REPLIES:
            rag, sql = state.get("rag") or {}, state.get("sql") or {}
            grounded = is_grounded(answer, rag.get("docs", []), bool(sql.get("result")))
            if not grounded:
                log_block(state["question"], "ungrounded")
            evidence = [d.page_content for d in rag.get("docs", [])]
            evidence += [state["question"], sql.get("sql") or "", sql.get("result") or ""]
            if unknown := unsupported_numbers(answer, *evidence):
                log_block(f"{state['question']} -> {', '.join(unknown)}", "unsupported_number")
                grounded = False
            if not grounded:
                answer += UNVERIFIED_NOTE

        answer, redactions = redact_pii(answer)
        if redactions:
            log_block(state["question"], "pii_redacted")
        update = {"answer": answer, "grounded": grounded, "redactions": redactions}
        if state["route"] != "out_of_scope":
            update["history"] = remember(state.get("history"), state["question"], answer)
        return update

    graph = StateGraph(AgentState)
    graph.add_node("input_guard", input_guard)
    graph.add_node("follow_up", follow_up)
    graph.add_node("router", router)
    graph.add_node("rag_agent", rag_agent)
    graph.add_node("sql_agent", sql_agent)
    graph.add_node("synthesize", synthesize)
    graph.add_node("action", action_graph)
    graph.add_node("refuse", refuse)
    graph.add_node("output_guard", output_guard)

    graph.add_edge(START, "input_guard")
    graph.add_conditional_edges(
        "input_guard",
        lambda s: END if s["blocked_rule"] else "follow_up",
        ["follow_up", END],
    )
    graph.add_conditional_edges(
        "follow_up",
        lambda s: END if s["blocked_rule"] else "router",
        ["router", END],
    )
    graph.add_conditional_edges(
        "router",
        lambda s: ROUTE_TARGETS[s["route"]],
        ["rag_agent", "sql_agent", "action", "refuse"],
    )
    graph.add_edge("rag_agent", "synthesize")
    graph.add_edge("sql_agent", "synthesize")
    graph.add_edge("synthesize", "output_guard")
    graph.add_edge("action", "output_guard")
    graph.add_edge("refuse", "output_guard")
    graph.add_edge("output_guard", END)
    return graph.compile(checkpointer=checkpointer)


async def create_agent(session: ClientSession, settings: Settings | None = None, checkpointer=None):
    s = settings or get_settings()
    llm = get_chat_model(s)
    tools = {t.name: t for t in await load_mcp_tools(session)}
    glossary = (await load_mcp_resources(session, uris=["docs://glossary"]))[0].as_string()

    async def run_sql(sql: str, trace_id: str) -> str:
        return tool_text(await tools["run_select"].ainvoke({"sql": sql, "trace_id": trace_id}))

    # Real category and product names, read once at startup, so the model never has to guess them.
    groups = parse_categories(await run_sql(CATEGORY_SQL, "startup"))
    categories = {name for subs in groups.values() for name in subs} | set(groups)
    products = await load_product_names(run_sql)
    if notes := category_notes(groups):
        glossary = f"{glossary}\n\n{notes}"

    return build_agent_graph(
        followup_rewriter=build_followup_rewriter(llm),
        classifier=build_classifier(llm),
        rag_graph=build_rag_graph(HybridRetriever(get_vector_store(s)), llm),
        sql_graph=build_sql_graph(run_sql, llm, glossary, products=products, categories=categories),
        action_graph=build_action_graph(llm, ACTION_TOOLS, max_actions=s.max_actions_per_thread),
        llm=llm,
        checkpointer=checkpointer,
    )

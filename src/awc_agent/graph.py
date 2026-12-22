from typing import TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_mcp_adapters.resources import load_mcp_resources
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.graph import END, START, StateGraph
from mcp import ClientSession

from awc_agent.config import Settings, get_settings
from awc_agent.guardrails.input_guard import BLOCKED_REPLY, check_input, log_block
from awc_agent.models import get_chat_model
from awc_agent.nodes.router import RouteName, build_classifier, route_question
from awc_agent.nodes.synthesizer import synthesize_answer
from awc_agent.rag.index import get_vector_store
from awc_agent.rag.retriever import HybridRetriever
from awc_agent.subgraphs.action_agent import build_action_graph
from awc_agent.subgraphs.rag_agent import RagState, build_rag_graph
from awc_agent.subgraphs.sql_agent import SqlState, build_sql_graph
from awc_agent.tools.actions import ACTION_TOOLS
from awc_agent.tools.mcp_client import tool_text

REFUSAL = "Sorry, I can only help with Adventure Works Cycles products, orders and policies."

ROUTE_TARGETS: dict[RouteName, list[str]] = {
    "docs": ["rag_agent"],
    "sql": ["sql_agent"],
    "hybrid": ["rag_agent", "sql_agent"],
    "action": ["action"],
    "out_of_scope": ["refuse"],
}


class AgentState(TypedDict, total=False):
    question: str
    route: RouteName
    sql_question: str
    docs_query: str
    rag: RagState
    sql: SqlState
    answer: str
    blocked_rule: str


def build_agent_graph(
    classifier: Runnable,
    rag_graph: Runnable,
    sql_graph: Runnable,
    action_graph: Runnable,
    llm: BaseChatModel,
    checkpointer=None,
):
    def input_guard(state: AgentState) -> AgentState:
        result = check_input(state["question"])
        if result.blocked:
            log_block(state["question"], result.rule)
            return {"route": "out_of_scope", "blocked_rule": result.rule, "answer": BLOCKED_REPLY}
        return {"blocked_rule": ""}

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
        return {"rag": await rag_graph.ainvoke({"question": state["docs_query"]})}

    async def sql_agent(state: AgentState) -> AgentState:
        return {"sql": await sql_graph.ainvoke({"question": state["sql_question"]})}

    async def synthesize(state: AgentState) -> AgentState:
        answer = await synthesize_answer(state["question"], state.get("rag"), state.get("sql"), llm)
        return {"answer": answer}

    def refuse(state: AgentState) -> AgentState:
        return {"answer": REFUSAL}

    graph = StateGraph(AgentState)
    graph.add_node("input_guard", input_guard)
    graph.add_node("router", router)
    graph.add_node("rag_agent", rag_agent)
    graph.add_node("sql_agent", sql_agent)
    graph.add_node("synthesize", synthesize)
    graph.add_node("action", action_graph)
    graph.add_node("refuse", refuse)

    graph.add_edge(START, "input_guard")
    graph.add_conditional_edges(
        "input_guard",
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
    graph.add_edge("synthesize", END)
    graph.add_edge("action", END)
    graph.add_edge("refuse", END)
    return graph.compile(checkpointer=checkpointer)


async def create_agent(session: ClientSession, settings: Settings | None = None, checkpointer=None):
    s = settings or get_settings()
    llm = get_chat_model(s)
    tools = {t.name: t for t in await load_mcp_tools(session)}
    glossary = (await load_mcp_resources(session, uris=["docs://glossary"]))[0].as_string()

    async def run_sql(sql: str) -> str:
        return tool_text(await tools["run_select"].ainvoke({"sql": sql}))

    return build_agent_graph(
        classifier=build_classifier(llm),
        rag_graph=build_rag_graph(HybridRetriever(get_vector_store(s)), llm),
        sql_graph=build_sql_graph(run_sql, llm, glossary),
        action_graph=build_action_graph(llm, ACTION_TOOLS),
        llm=llm,
        checkpointer=checkpointer,
    )

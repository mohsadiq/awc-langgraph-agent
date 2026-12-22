from typing import Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from awc_agent.guardrails.input_guard import log_block

CANCELLED = "Okay, I've cancelled that request. Nothing was changed."
NEED_DETAILS = "Could you give me a few more details so I can do that?"
LIMIT_REACHED = (
    "I've reached the limit of actions I can take in one conversation. "
    "Please contact customer service at help@awc.example.com for further requests."
)

PLANNER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You turn a customer's request to Adventure Works Cycles into exactly ONE tool call.\n"
            "- Use only values the customer actually stated.\n"
            "- Never invent order IDs, line items, reasons, product names or quantities. "
            "Leave optional fields at their defaults.\n"
            "- If required information is missing, do not call a tool; ask for it in one sentence.",
        ),
        ("human", "{question}"),
    ]
)


class ActionState(TypedDict, total=False):
    question: str
    proposal: dict[str, Any] | None
    answer: str
    action_count: int


def build_action_graph(
    llm: BaseChatModel, tools: list[BaseTool], checkpointer=None, max_actions: int = 3
):
    tools_by_name = {t.name: t for t in tools}
    planner = PLANNER_PROMPT | llm.bind_tools(tools)

    async def plan(state: ActionState) -> ActionState:
        msg = await planner.ainvoke({"question": state["question"]})
        calls = [c for c in msg.tool_calls if c["name"] in tools_by_name]
        if not calls:
            return {"proposal": None, "answer": msg.content or NEED_DETAILS}
        # Checked only for real tool calls, so a misrouted question still gets an answer,
        # and before approval, so a reviewer is never asked to approve a refused action.
        if state.get("action_count", 0) >= max_actions:
            log_block(state["question"], "action_limit")
            return {"proposal": None, "answer": LIMIT_REACHED}
        return {"proposal": {"name": calls[0]["name"], "args": calls[0]["args"]}}

    def approve(state: ActionState) -> ActionState:
        decision = interrupt({"proposal": state["proposal"]})
        if decision["type"] == "reject":
            return {"proposal": None, "answer": CANCELLED}
        if decision["type"] == "edit":
            return {"proposal": {**state["proposal"], "args": decision["args"]}}
        return {}

    async def execute(state: ActionState) -> ActionState:
        proposal = state["proposal"]
        try:
            result = await tools_by_name[proposal["name"]].ainvoke(proposal["args"])
        except ValidationError as e:
            return {"answer": f"Sorry, I couldn't do that: {e.errors()[0]['msg']}."}
        return {"answer": result, "action_count": state.get("action_count", 0) + 1}

    def has_proposal(state: ActionState) -> bool:
        return state.get("proposal") is not None

    graph = StateGraph(ActionState)
    graph.add_node("plan", plan)
    graph.add_node("approve", approve)
    graph.add_node("execute", execute)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", has_proposal, {True: "approve", False: END})
    graph.add_conditional_edges("approve", has_proposal, {True: "execute", False: END})
    graph.add_edge("execute", END)
    return graph.compile(checkpointer=checkpointer)

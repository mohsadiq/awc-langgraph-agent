from typing import Protocol, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from awc_agent.guardrails.input_guard import contains_injection, log_block
from awc_agent.rag.answer import NOT_FOUND_REPLY, Answer, generate_answer

GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You check whether a document chunk helps answer a customer question "
            "for a bike company. Reply with only 'yes' or 'no'.",
        ),
        ("human", "Question: {question}\n\nChunk:\n{chunk}"),
    ]
)

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the customer question as a short search query for a bike company's "
            "policies, manuals and product catalog. Reply with only the query.",
        ),
        ("human", "{question}"),
    ]
)


class Retriever(Protocol):
    def invoke(self, query: str) -> list[Document]: ...


class RagState(TypedDict, total=False):
    question: str
    query: str
    docs: list[Document]
    rewrites: int
    answer: Answer
    filtered: list[str]


def build_rag_graph(retriever: Retriever, llm: BaseChatModel, max_rewrites: int = 1):
    grader = GRADE_PROMPT | llm | StrOutputParser()
    rewriter = REWRITE_PROMPT | llm | StrOutputParser()

    def retrieve(state: RagState) -> RagState:
        query = state.get("query") or state["question"]
        safe, filtered = [], list(state.get("filtered", []))
        for doc in retriever.invoke(query):
            if contains_injection(doc.page_content):
                log_block(f"{doc.id}: {doc.page_content}", "doc_injection")
                filtered.append(doc.id)
            else:
                safe.append(doc)
        return {"query": query, "docs": safe, "filtered": filtered}

    def grade(state: RagState) -> RagState:
        # One model call per chunk, run in parallel. Verdicts come back in chunk order.
        verdicts = grader.batch(
            [{"question": state["question"], "chunk": d.page_content} for d in state["docs"]]
        )
        relevant = [
            d
            for d, verdict in zip(state["docs"], verdicts, strict=True)
            if verdict.strip().lower().startswith("yes")
        ]
        return {"docs": relevant}

    def rewrite(state: RagState) -> RagState:
        query = rewriter.invoke({"question": state["question"]}).strip().strip("\"'")
        return {"query": query, "rewrites": state.get("rewrites", 0) + 1}

    def generate(state: RagState) -> RagState:
        return {"answer": generate_answer(state["question"], state["docs"], llm)}

    def not_found(state: RagState) -> RagState:
        return {"answer": Answer(text=NOT_FOUND_REPLY, found=False)}

    def after_grade(state: RagState) -> str:
        if state["docs"]:
            return "generate"
        if state.get("rewrites", 0) < max_rewrites:
            return "rewrite"
        return "not_found"

    graph = StateGraph(RagState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("rewrite", rewrite)
    graph.add_node("generate", generate)
    graph.add_node("not_found", not_found)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "not_found"])
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", END)
    graph.add_edge("not_found", END)
    return graph.compile()

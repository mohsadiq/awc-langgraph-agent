import pytest
from langchain_core.runnables import RunnableLambda

from awc_agent.nodes.router import FALLBACK, RouteSignals, decide_route, route_question


@pytest.mark.parametrize(
    ("off_topic", "wants_action", "needs_database", "needs_documents", "expected"),
    [
        (True, True, True, True, "out_of_scope"),
        (False, True, True, False, "action"),
        (False, False, True, True, "hybrid"),
        (False, False, True, False, "sql"),
        (False, False, False, True, "docs"),
        (False, False, False, False, "docs"),
    ],
)
def test_decide_route_priorities(
    off_topic, wants_action, needs_database, needs_documents, expected
):
    signals = RouteSignals(
        off_topic=off_topic,
        wants_action=wants_action,
        needs_database=needs_database,
        needs_documents=needs_documents,
    )

    assert decide_route(signals) == expected


def test_router_falls_back_when_classifier_fails():
    def broken(_):
        raise ValueError("model returned invalid JSON")

    assert route_question("anything", RunnableLambda(broken)) == FALLBACK

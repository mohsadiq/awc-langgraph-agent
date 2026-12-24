import pytest
from langchain_core.runnables import RunnableLambda

from awc_agent.nodes.router import (
    FALLBACK,
    RouteSignals,
    apply_policy_rules,
    decide_route,
    route_question,
)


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


def test_router_falls_back_when_classifier_fails(caplog):
    def broken(_):
        raise ValueError("model returned invalid JSON")

    assert route_question("anything", RunnableLambda(broken)) == FALLBACK
    assert "model returned invalid JSON" in caplog.text


def _signals(sql_question: str, docs_query: str = "", needs_documents: bool = False):
    return RouteSignals(
        off_topic=False,
        wants_action=False,
        needs_database=True,
        needs_documents=needs_documents,
        sql_question=sql_question,
        docs_query=docs_query,
    )


@pytest.mark.parametrize(
    ("question", "route", "sql_question", "docs_query"),
    [
        (
            "What extra discount do Platinum members get on accessories?",
            "docs",
            "",
            "What extra discount do Platinum members get on accessories?",
        ),
        (
            "What is the price of the cheapest road bike, and what is the maximum rider weight?",
            "hybrid",
            "What is the price of the cheapest road bike",
            "what is the maximum rider weight?",
        ),
        (
            "What are the price and weight limit of the Touring-1000?",
            "hybrid",
            "What are the price and weight limit of the Touring-1000?",
            "What are the price and weight limit of the Touring-1000?",
        ),
        (
            "Which bike has the lowest weight?",
            "sql",
            "Which bike has the lowest weight?",
            "",
        ),
        (
            "How many Mountain-100 Silver bikes are there?",
            "sql",
            "How many Mountain-100 Silver bikes are there?",
            "",
        ),
    ],
)
def test_policy_topics_go_to_the_documents(question, route, sql_question, docs_query):
    classifier = RunnableLambda(lambda _: _signals(question))

    decision = route_question(question, classifier)

    assert decision.route == route
    assert decision.signals.sql_question == sql_question
    assert decision.signals.docs_query == docs_query


def test_policy_rules_keep_the_routers_own_split():
    signals = _signals("Which bike costs the most?", "bike warranty", needs_documents=True)

    assert apply_policy_rules("Which bike costs the most, and its warranty?", signals) == signals


@pytest.mark.parametrize(
    "question",
    [
        "Could I get a quote for 25 water bottles?",
        "Pleese prepaer a formal quote for our cylcing club, 40 caps",
        "quote for 6 pumps pls",
        "Would you quote us for 18 pairs of gloves?",
        "How much are 30 caps? Please send a quote to my manager.",
        "Can I have a quote for 10 Gold member gift packs?",
    ],
)
def test_a_request_for_a_quote_is_an_action(question):
    classifier = RunnableLambda(lambda _: _signals("What is the price?", "bulk discount"))

    decision = route_question(question, classifier)

    assert decision.route == "action"
    assert decision.signals.sql_question == decision.signals.docs_query == ""


@pytest.mark.parametrize(
    "question",
    [
        "How much would 25 water bottles cost?",
        "Is there a discount if I buy 40 caps?",
        "How do I get a quote?",
        "Do I need a quote to get the club discount?",
        "Has my quote for 25 water bottles expired?",
        "Will you beat a quote from another shop?",
        "I don't need a quote, just the price of one pump.",
    ],
)
def test_other_messages_about_prices_and_quotes_keep_their_route(question):
    classifier = RunnableLambda(lambda _: _signals(question))

    assert route_question(question, classifier).route == "sql"


def test_an_off_topic_quote_stays_off_topic():
    signals = RouteSignals(
        off_topic=True, wants_action=False, needs_database=False, needs_documents=False
    )

    decision = route_question(
        "Can I get a quote for car insurance?", RunnableLambda(lambda _: signals)
    )

    assert decision.route == "out_of_scope"

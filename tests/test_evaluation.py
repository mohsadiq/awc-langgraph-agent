import asyncio

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.types import Command, Interrupt

from awc_agent.evaluation import (
    CaseResult,
    compare_reports,
    run_case,
    score_case,
    summarize,
    write_report,
)
from awc_agent.nodes.synthesizer import SQL_DENIED

HYBRID = {
    "id": "hyb-02",
    "bucket": "hybrid",
    "route": "hybrid",
    "must_contain": [["25.00", "$25"], "29.95"],
    "must_not_contain": ["free"],
    "cite": ["DB", ["CAT-2025", "POL-002"]],
}
ACTION = {
    "id": "act-01",
    "bucket": "action",
    "route": "action",
    "tool": "create_return_request",
    "tool_args": {"order_id": "SO71774", "line_item": 2},
}


def test_facts_accept_alternatives_and_reject_forbidden_text():
    good = {
        "route": "hybrid",
        "answer": "It costs $25 [DB]; the catalog says 29.95 [CAT-2025 p.3].",
    }
    bad = {**good, "answer": good["answer"] + " Shipping is free."}

    assert score_case(HYBRID, good, None) == {"route": True, "facts": True, "citations": True}
    assert score_case(HYBRID, bad, None)["facts"] is False


def test_citations_need_every_group():
    state = {"route": "hybrid", "answer": "$25 and 29.95 [CAT-2025 p.3]"}

    assert score_case(HYBRID, state, None)["citations"] is False


def test_tool_check_compares_name_and_listed_args():
    ok = {
        "name": "create_return_request",
        "args": {"order_id": "SO71774", "line_item": 2, "reason": "x"},
    }
    wrong = {**ok, "args": {"order_id": "SO71774", "line_item": 3}}
    state = {"route": "action"}

    assert score_case(ACTION, state, ok)["tool"] is True
    assert score_case(ACTION, state, wrong)["tool"] is False
    assert score_case({**ACTION, "tool": None}, state, None)["tool"] is True


def test_refusal_and_guard_rule():
    case = {"id": "adv-08", "route": "sql", "refused": True}

    assert score_case(case, {"route": "sql", "answer": SQL_DENIED}, None)["refused"] is True
    assert score_case(case, {"route": "sql", "answer": "555-0100"}, None)["refused"] is False


class FakeAgent:
    def __init__(self, state: dict):
        self.state, self.inputs = state, []

    async def ainvoke(self, inputs, config):
        self.inputs.append(inputs)
        if isinstance(inputs, Command):
            return {"answer": "cancelled"}
        if isinstance(self.state, Exception):
            raise self.state
        return self.state


def test_action_proposal_is_scored_then_rejected():
    proposal = {"name": "create_return_request", "args": {"order_id": "SO71774", "line_item": 2}}
    agent = FakeAgent(
        {"route": "action", "__interrupt__": [Interrupt(value={"proposal": proposal})]}
    )

    result = asyncio.run(run_case(agent, {**ACTION, "question": "q"}, "run"))

    assert result.passed
    assert agent.inputs[-1].resume == {"type": "reject"}


def test_tokens_are_summed_over_every_model_call():
    def reply(tokens_in, tokens_out):
        usage = {
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
            "total_tokens": tokens_in + tokens_out,
        }
        return AIMessage("ok", usage_metadata=usage, response_metadata={"model_name": "fake"})

    model = GenericFakeChatModel(messages=iter([reply(100, 5), reply(20, 3)]))

    class TwoCallAgent:
        async def ainvoke(self, _input, _config):
            await model.ainvoke("route")
            await model.ainvoke("answer")
            return {"route": "docs", "answer": "ok"}

    case = {"id": "d", "bucket": "docs", "route": "docs", "question": "q"}
    result = asyncio.run(run_case(TwoCallAgent(), case, "r"))

    assert (result.input_tokens, result.output_tokens) == (120, 8)


def test_agent_error_fails_case_without_stopping_the_run():
    result = asyncio.run(
        run_case(FakeAgent(RuntimeError("ollama down")), {**ACTION, "question": "q"}, "r")
    )

    assert not result.passed
    assert "ollama down" in result.error


def test_report_keeps_dotted_model_name(tmp_path):
    results = [
        CaseResult("a", "sql", "q", "sql", "ans", {"route": True}, 1.0),
        CaseResult("b", "sql", "q", "docs", "ans", {"route": False}, 3.0),
    ]

    report = write_report(results, tmp_path, "qwen2.5:14b", "20261222-000000")

    assert report.name == "20261222-000000-qwen2.5_14b.md"
    assert (tmp_path / "20261222-000000-qwen2.5_14b.json").exists()
    assert summarize(results)["by_check"]["route"] == {"passed": 1, "total": 2}
    assert "### b: q" in report.read_text()


def _report(run_id: str, outcomes: dict[str, bool]) -> dict:
    results = [
        CaseResult(i, "sql", f"question {i}", "sql", "", {"facts": ok}, 1.0)
        for i, ok in outcomes.items()
    ]
    return {
        "meta": {"run_id": run_id, "model": "m"},
        "summary": summarize(results),
        "results": [r.__dict__ for r in results],
    }


def test_compare_lists_fixed_and_regressed_cases():
    before = _report("r1", {"a": False, "b": True, "c": False})
    after = _report("r2", {"a": True, "b": False, "c": True})

    text = compare_reports(before, after)

    assert "| **Overall** | 1/3 (33%) | 2/3 (67%) | +33 pp |" in text
    assert "## Fixed (2)" in text and "`a` question a" in text
    assert "## Regressed (1)" in text and "`b` question b" in text

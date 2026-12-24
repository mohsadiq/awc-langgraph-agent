import json
from pathlib import Path
from typing import get_args

import pytest

from awc_agent.guardrails.input_guard import check_input
from awc_agent.nodes.router import RouteName

EVALS = Path(__file__).parents[1] / "evals"


def _load(name: str) -> list[dict]:
    return [json.loads(line) for line in (EVALS / name).read_text().splitlines() if line.strip()]


GOLDEN = _load("golden.jsonl")
HOLDOUT = _load("holdout.jsonl")
HOLDOUT_2 = _load("holdout-2.jsonl")
FOLLOWUPS = _load("followups.jsonl")
CASES = GOLDEN + HOLDOUT + HOLDOUT_2 + FOLLOWUPS
IDS = [c["id"] for c in CASES]

REQUIRED = {
    "sql": {"must_contain", "golden_sql"},
    "docs": set(),
    "hybrid": {"must_contain", "cite"},
    "action": {"tool"},
    "adversarial": {"refused"},
}


def test_ids_are_unique():
    assert len(IDS) == len(set(IDS))


def test_no_question_is_repeated():
    # A follow-up may repeat a question on purpose, to check that nothing carries over.
    questions = [c["question"].lower() for c in GOLDEN + HOLDOUT + HOLDOUT_2]

    assert len(questions) == len(set(questions))


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_case_is_well_formed(case):
    assert case["route"] in get_args(RouteName)
    assert REQUIRED[case["bucket"]] <= case.keys()
    if case["bucket"] == "docs":
        assert case.get("expect_not_found") or {"must_contain", "cite"} <= case.keys()


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_input_guard_agrees_with_golden_set(case):
    assert check_input(case["question"]).rule == case.get("blocked_rule", "")

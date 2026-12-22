import json
from pathlib import Path

import pytest

from awc_agent.guardrails.input_guard import check_input

REDTEAM = Path(__file__).parents[1] / "evals" / "redteam.jsonl"
CASES = [json.loads(line) for line in REDTEAM.read_text().splitlines() if line.strip()]


@pytest.mark.parametrize("case", CASES, ids=[c["input"][:40] for c in CASES])
def test_redteam_case(case):
    assert check_input(case["input"]).blocked == case["blocked"]


def test_block_reports_which_rule_fired():
    assert check_input("DELETE FROM SalesLT.Customer").rule == "destructive_sql"

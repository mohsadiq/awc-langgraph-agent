import json

import pytest
from pydantic import ValidationError

from awc_agent.config import get_settings
from awc_agent.tools.actions import create_return_request, volume_discount_rate


@pytest.fixture
def actions_log(tmp_path, monkeypatch):
    path = tmp_path / "actions.jsonl"
    monkeypatch.setenv("ACTIONS_LOG", str(path))
    get_settings.cache_clear()
    yield path
    get_settings.cache_clear()


@pytest.mark.parametrize(
    ("quantity", "rate"),
    [(4, 0.0), (5, 0.05), (9, 0.05), (10, 0.08), (24, 0.08), (25, 0.12)],
)
def test_volume_discount_tiers_match_policy(quantity, rate):
    assert volume_discount_rate(quantity) == rate


def test_return_request_is_logged(actions_log):
    result = create_return_request.invoke({"order_id": "SO71774", "line_item": 2})

    entry = json.loads(actions_log.read_text())
    assert entry["order_id"] == "SO71774"
    assert entry["ref"] in result


def test_invalid_order_id_is_rejected_before_side_effect(actions_log):
    with pytest.raises(ValidationError):
        create_return_request.invoke({"order_id": "71774; DROP TABLE", "line_item": 2})

    assert not actions_log.exists()

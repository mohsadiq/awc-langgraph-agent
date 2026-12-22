import os

import pytest
from langsmith import utils as ls_utils
from pydantic import SecretStr

from awc_agent.config import Settings
from awc_agent.observability import configure_tracing, run_config

LANGSMITH_VARS = (
    "LANGSMITH_TRACING",
    "LANGSMITH_API_KEY",
    "LANGSMITH_PROJECT",
    "LANGSMITH_ENDPOINT",
)


@pytest.fixture(autouse=True)
def clean_env():
    saved = {v: os.environ.pop(v) for v in LANGSMITH_VARS if v in os.environ}
    yield
    # configure_tracing writes os.environ directly, so restore it by hand.
    for v in LANGSMITH_VARS:
        os.environ.pop(v, None)
    os.environ.update(saved)
    ls_utils.get_env_var.cache_clear()


def test_tracing_exports_settings_when_key_is_set():
    settings = Settings(
        langsmith_tracing=True, langsmith_api_key=SecretStr("lsv2-test"), langsmith_project="p"
    )

    assert configure_tracing(settings)
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "lsv2-test"
    assert os.environ["LANGSMITH_PROJECT"] == "p"


def test_tracing_stays_off_without_key():
    assert not configure_tracing(Settings(langsmith_tracing=True, langsmith_api_key=None))
    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert "LANGSMITH_API_KEY" not in os.environ


def test_api_key_is_not_shown_in_settings_repr():
    settings = Settings(langsmith_api_key=SecretStr("lsv2-secret"))

    assert "lsv2-secret" not in repr(settings)


def test_run_config_labels_the_run():
    config = run_config("t1", "abc123", ["eval"], case_id="sql-01")

    assert config["configurable"] == {"thread_id": "t1"}
    assert config["metadata"] == {"trace_id": "abc123", "thread_id": "t1", "case_id": "sql-01"}
    assert config["tags"] == ["eval"]

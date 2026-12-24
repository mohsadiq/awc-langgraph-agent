import pytest

from awc_agent.config import Settings
from awc_agent.models import get_chat_model


def _settings(tmp_path, **overrides) -> Settings:
    return Settings(_env_file=tmp_path / "none", **overrides)


def test_openai_key_is_read_from_the_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("LLM_PROVIDER=openai\nLLM_MODEL=gpt-6-luna\nOPENAI_API_KEY=sk-test\n")

    model = get_chat_model(Settings(_env_file=env))

    assert model.openai_api_key.get_secret_value() == "sk-test"
    assert (model.reasoning_effort, model.temperature) == ("none", 0)


def test_openai_sends_no_temperature_while_reasoning(tmp_path):
    model = get_chat_model(
        _settings(
            tmp_path,
            llm_provider="openai",
            llm_model="gpt-6.2-sol",
            openai_api_key="sk-test",
            openai_reasoning_effort="low",
        )
    )

    assert (model.reasoning_effort, model.temperature) == ("low", None)


def test_openai_without_a_key_says_what_to_set(tmp_path):
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        get_chat_model(_settings(tmp_path, llm_provider="openai", openai_api_key=""))

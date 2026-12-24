from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from awc_agent.config import Settings, get_settings


def _openai_options(s: Settings) -> dict[str, Any]:
    options = {
        "api_key": s.require_openai_key("LLM_PROVIDER"),
        "reasoning_effort": s.openai_reasoning_effort,
    }
    # OpenAI models can reject a temperature while reasoning is on.
    if s.openai_reasoning_effort == "none":
        options["temperature"] = 0
    return options


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    s = settings or get_settings()
    if s.llm_provider == "openai":
        options = _openai_options(s)
    elif s.llm_provider == "ollama":
        options = {"temperature": 0, "base_url": s.ollama_base_url}
    else:
        options = {"temperature": 0}
    return init_chat_model(s.llm_model, model_provider=s.llm_provider, **options)

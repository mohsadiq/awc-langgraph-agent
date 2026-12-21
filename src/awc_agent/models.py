from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from awc_agent.config import Settings, get_settings


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    s = settings or get_settings()
    extra = {"base_url": s.ollama_base_url} if s.llm_provider == "ollama" else {}
    return init_chat_model(s.llm_model, model_provider=s.llm_provider, temperature=0, **extra)

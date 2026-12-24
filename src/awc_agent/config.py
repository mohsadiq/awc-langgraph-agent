from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"

    chroma_dir: Path = Path(".chroma")
    chroma_collection: str = "awc_docs"

    llm_provider: str = "ollama"
    llm_model: str = "qwen2.5:14b"
    openai_api_key: SecretStr | None = None
    openai_reasoning_effort: str = "none"

    sqlguard_dir: Path = Path("../sqlguard-mcp")
    # Installed sqlguard-mcp command (Docker). Empty: run it from sqlguard_dir with uv.
    sqlguard_command: str = ""

    actions_log: Path = Path("actions.jsonl")
    checkpoint_db: Path = Path("checkpoints.db")
    guard_log: Path = Path("guard.jsonl")
    max_actions_per_thread: int = 3

    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "awc-langgraph-agent"
    langsmith_endpoint: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()

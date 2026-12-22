"""LangSmith tracing setup and per-run metadata."""

import os
import uuid
from typing import Any

from langsmith import utils as ls_utils

from awc_agent.config import Settings

RUN_NAME = "awc-agent"


def configure_tracing(settings: Settings) -> bool:
    """Export the LangSmith settings that LangChain reads from the environment.

    Returns True if tracing is on. Tracing stays off when no API key is set.
    """
    key = settings.langsmith_api_key.get_secret_value() if settings.langsmith_api_key else ""
    enabled = settings.langsmith_tracing and bool(key)
    os.environ["LANGSMITH_TRACING"] = "true" if enabled else "false"
    if enabled:
        os.environ["LANGSMITH_API_KEY"] = key
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
        if settings.langsmith_endpoint:
            os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    # langsmith caches environment lookups, so clear the cache after changing them.
    ls_utils.get_env_var.cache_clear()
    return enabled


def new_trace_id() -> str:
    return uuid.uuid4().hex[:12]


def run_config(
    thread_id: str, trace_id: str, tags: list[str] | None = None, **metadata: Any
) -> dict[str, Any]:
    """LangGraph config for one agent run, labelled so it can be found in LangSmith."""
    return {
        "configurable": {"thread_id": thread_id},
        "run_name": RUN_NAME,
        "tags": tags or [],
        "metadata": {"trace_id": trace_id, "thread_id": thread_id, **metadata},
    }

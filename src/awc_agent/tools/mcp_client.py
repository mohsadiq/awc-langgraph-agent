import os
import shlex

from langchain_mcp_adapters.client import MultiServerMCPClient

from awc_agent.config import Settings, get_settings


def _server_env() -> dict[str, str]:
    # The MCP SDK only passes a few safe variables (PATH, HOME...) to the server process,
    # so forward the sqlguard settings explicitly.
    env = {k: v for k, v in os.environ.items() if k.startswith("SQLGUARD_")}
    env["FASTMCP_LOG_LEVEL"] = "WARNING"
    return env


def server_command(settings: Settings) -> tuple[str, list[str]]:
    if settings.sqlguard_command:
        command, *args = shlex.split(settings.sqlguard_command)
        return command, args
    server_dir = settings.sqlguard_dir.resolve()
    return "uv", [
        "run",
        "--directory",
        str(server_dir),
        "--env-file",
        str(server_dir / ".env.mcp"),
        "sqlguard-mcp",
    ]


def get_mcp_client(settings: Settings | None = None) -> MultiServerMCPClient:
    command, args = server_command(settings or get_settings())
    return MultiServerMCPClient(
        {"sqlguard": {"transport": "stdio", "command": command, "args": args, "env": _server_env()}}
    )


def tool_text(result: object) -> str:
    """Flatten an MCP tool result (str or list of content blocks) to plain text."""
    if isinstance(result, str):
        return result
    return "\n".join(b["text"] for b in result if isinstance(b, dict) and b.get("type") == "text")

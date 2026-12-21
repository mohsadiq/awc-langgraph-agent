from langchain_mcp_adapters.client import MultiServerMCPClient

from awc_agent.config import Settings, get_settings


def get_mcp_client(settings: Settings | None = None) -> MultiServerMCPClient:
    s = settings or get_settings()
    server_dir = s.sqlguard_dir.resolve()
    return MultiServerMCPClient(
        {
            "sqlguard": {
                "transport": "stdio",
                "command": "uv",
                "args": [
                    "run",
                    "--directory",
                    str(server_dir),
                    "--env-file",
                    str(server_dir / ".env.mcp"),
                    "sqlguard-mcp",
                ],
                "env": {"FASTMCP_LOG_LEVEL": "WARNING"},
            }
        }
    )


def tool_text(result: object) -> str:
    """Flatten an MCP tool result (str or list of content blocks) to plain text."""
    if isinstance(result, str):
        return result
    return "\n".join(b["text"] for b in result if isinstance(b, dict) and b.get("type") == "text")

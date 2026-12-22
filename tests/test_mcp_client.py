from awc_agent.config import Settings
from awc_agent.tools.mcp_client import server_command, tool_text


def test_tool_text_flattens_content_blocks():
    result = [{"type": "text", "text": "a"}, {"type": "image"}, {"type": "text", "text": "b"}]

    assert tool_text(result) == "a\nb"
    assert tool_text("plain") == "plain"


def test_installed_command_is_used_when_set(tmp_path):
    settings = Settings(sqlguard_command="sqlguard-mcp --flag", sqlguard_dir=tmp_path)

    assert server_command(settings) == ("sqlguard-mcp", ["--flag"])


def test_default_runs_sqlguard_from_its_folder_with_uv(tmp_path):
    command, args = server_command(Settings(sqlguard_command="", sqlguard_dir=tmp_path))

    assert command == "uv"
    assert args[args.index("--directory") + 1] == str(tmp_path.resolve())

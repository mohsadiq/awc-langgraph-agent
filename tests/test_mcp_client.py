from awc_agent.tools.mcp_client import tool_text


def test_tool_text_flattens_content_blocks():
    result = [{"type": "text", "text": "a"}, {"type": "image"}, {"type": "text", "text": "b"}]

    assert tool_text(result) == "a\nb"
    assert tool_text("plain") == "plain"

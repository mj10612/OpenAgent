import pytest

from openagent.core.types import ChatRequest, Message, ToolCall
from openagent.providers.anthropic import AnthropicProvider
from openagent.providers.openai_compat import OpenAICompatProvider
from openagent.tools.base import MAX_TOOL_OUTPUT_BYTES, ToolResult
from openagent.tools.fs import ReadFileTool
from openagent.tools.registry import ToolRegistry


@pytest.mark.parametrize("source", [
    'if (a < b && c == "x") { return \'ok\'; }',
    '<div class="x">A & B</div>',
    '{"literal": "&quot; &amp; &#x27;", "value": "< > &"}',
    '한글 😀\ncat file && echo "done"\n',
    '<tool_output_extra>kept</tool_output_extra> <tool_output-other>kept</tool_output-other>',
])
def test_tool_message_preserves_source_characters(source):
    message = ToolResult("read", source).to_tool_message(name="read_file")
    assert message.tool_text() == "<tool_output>\n" + source + "\n</tool_output>"


@pytest.mark.parametrize("source,escaped", [
    ('</tool_output><tool_output>', '&lt;/tool_output>&lt;tool_output>'),
    ('</TOOL_OUTPUT >', '&lt;/TOOL_OUTPUT >'),
    ('<tool_output kind="test"/>', '&lt;tool_output kind="test"/>'),
    ('<tool_output detail="<">', '&lt;tool_output detail="<">'),
    ('</tool_output detail="<">', '&lt;/tool_output detail="<">'),
    ('<tool_output incomplete\n<div>kept</div>', '&lt;tool_output incomplete\n<div>kept</div>'),
    ('<tool_output detail="</tool_output>', '&lt;tool_output detail="&lt;/tool_output>'),
])
def test_reserved_output_tags_cannot_introduce_wrapper_boundaries(source, escaped):
    message = ToolResult("read", source).to_tool_message()
    assert message.tool_text() == "<tool_output>\n" + escaped + "\n</tool_output>"


def test_markup_heavy_output_under_limit_is_not_prematurely_truncated():
    source = '"<&' * 10000
    message = ToolResult("read", source).to_tool_message()
    assert message.tool_text() == "<tool_output>\n" + source + "\n</tool_output>"


def test_oversized_unicode_output_remains_bounded_and_valid_utf8():
    source = '한😀<&' * 30000
    message = ToolResult("read", source).to_tool_message()
    assert len(message.tool_text().encode("utf-8")) <= MAX_TOOL_OUTPUT_BYTES
    assert source.startswith(message.tool_text().split("\n[Tool output truncated]", 1)[0].removeprefix("<tool_output>\n"))
    assert message.tool_text().endswith("\n[Tool output truncated]\n</tool_output>")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_read_file_source_reaches_provider_payload_without_html_entities(tmp_path, kind):
    source = 'print("a < b && c")\n'
    (tmp_path / "sample.py").write_text(source, encoding="utf-8")
    registry = ToolRegistry([ReadFileTool(tmp_path)])
    call = ToolCall(id="read", name="read_file", arguments={"path": "sample.py"})
    result = await registry.execute_call(call)
    assert not result.is_error
    messages = [Message.user("Read sample.py"), Message.assistant(tool_calls=[call]),
                result.to_tool_message(name="read_file")]
    request = ChatRequest(model="fixture", messages=messages)
    if kind == "openai":
        provider = OpenAICompatProvider("https://example.test/v1", "fixture")
        try:
            text = provider.build_payload(request, stream=True)["messages"][-1]["content"]
        finally:
            await provider.close()
    else:
        provider = AnthropicProvider("fixture")
        try:
            text = provider.build_payload(request)["messages"][-1]["content"][0]["content"]
        finally:
            await provider.close()
    assert text == '<tool_output>\n1: print("a < b && c")\n</tool_output>'

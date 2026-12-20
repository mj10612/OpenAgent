import json

import httpx
import pytest

from openagent.core.events import DoneEvent, ErrorEvent, UsageEvent
from openagent.core.types import ChatRequest, Message, Usage
from openagent.providers.anthropic import AnthropicProvider
from openagent.providers.gemini import GeminiProvider
from openagent.providers.ollama import OllamaProvider
from openagent.runner import AgentRunner
from openagent.session.store import SessionStore


def response_for(provider_class, chunks):
    if provider_class is OllamaProvider:
        body = "".join(json.dumps(chunk) + "\n" for chunk in chunks)
        content_type = "application/x-ndjson"
    else:
        body = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks)
        content_type = "text/event-stream"
    return httpx.Response(200, text=body, headers={"content-type": content_type})


async def stream_events(provider_class, chunks):
    response = response_for(provider_class, chunks)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: response)) as client:
        provider = provider_class("fixture", client=client)
        events = [event async for event in provider.stream(ChatRequest(
            model="fixture", messages=[Message.user("Hello")],
        ))]
    assert response.is_closed
    assert isinstance(events[-1], DoneEvent)
    assert events[-1].message.text == "ok"
    assert not any(isinstance(event, ErrorEvent) for event in events)
    return events


def gemini_terminal(usage):
    return {"usageMetadata": usage, "candidates": [{"finishReason": "STOP", "content": {
        "role": "model", "parts": [{"text": "ok"}],
    }}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("usage", [
    {"promptTokenCount": None}, {"candidatesTokenCount": None},
    {"thoughtsTokenCount": None}, {"cachedContentTokenCount": None},
    {"promptTokenCount": None, "candidatesTokenCount": None,
     "thoughtsTokenCount": None, "cachedContentTokenCount": None}, None,
])
async def test_gemini_null_usage_preserves_previous_snapshot(usage):
    events = await stream_events(GeminiProvider, [
        {"usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 5,
                           "thoughtsTokenCount": 2, "cachedContentTokenCount": 3}},
        gemini_terminal(usage),
    ])
    expected = Usage(prompt_tokens=12, completion_tokens=7, reasoning_tokens=2, cached_tokens=3)
    assert events[-1].usage == expected
    assert [event.usage for event in events if isinstance(event, UsageEvent)] == [expected, expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("field,expected", [
    ("promptTokenCount", Usage(prompt_tokens=0, completion_tokens=7, reasoning_tokens=2, cached_tokens=3)),
    ("candidatesTokenCount", Usage(prompt_tokens=12, completion_tokens=2, reasoning_tokens=2, cached_tokens=3)),
    ("thoughtsTokenCount", Usage(prompt_tokens=12, completion_tokens=5, reasoning_tokens=0, cached_tokens=3)),
    ("cachedContentTokenCount", Usage(prompt_tokens=12, completion_tokens=7, reasoning_tokens=2, cached_tokens=0)),
])
async def test_gemini_explicit_zero_replaces_previous_count(field, expected):
    events = await stream_events(GeminiProvider, [
        {"usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 5,
                           "thoughtsTokenCount": 2, "cachedContentTokenCount": 3}},
        gemini_terminal({field: 0}),
    ])
    assert events[-1].usage == expected


def anthropic_chunks(start_usage, delta_usage):
    return [
        {"type": "message_start", "message": {"usage": start_usage}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": delta_usage},
        {"type": "message_stop"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("field,expected", [
    ("input_tokens", Usage(prompt_tokens=5, completion_tokens=4, cached_tokens=3)),
    ("cache_read_input_tokens", Usage(prompt_tokens=12, completion_tokens=4)),
    ("cache_creation_input_tokens", Usage(prompt_tokens=13, completion_tokens=4, cached_tokens=3)),
    ("output_tokens", Usage(prompt_tokens=15, completion_tokens=0, cached_tokens=3)),
])
async def test_anthropic_null_start_usage_only_defaults_missing_count(field, expected):
    usage = {"input_tokens": 10, "cache_read_input_tokens": 3,
             "cache_creation_input_tokens": 2, "output_tokens": 4}
    usage[field] = None
    events = await stream_events(AnthropicProvider, anthropic_chunks(usage, None))
    assert events[-1].usage == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("output_tokens,expected", [(None, 4), (0, 0), (8, 8)])
async def test_anthropic_null_delta_preserves_output_but_zero_is_explicit(output_tokens, expected):
    events = await stream_events(AnthropicProvider, anthropic_chunks(
        {"input_tokens": 10, "output_tokens": 4}, {"output_tokens": output_tokens},
    ))
    assert events[-1].usage == Usage(prompt_tokens=10, completion_tokens=expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt,completion,expected", [
    (None, 5, Usage(completion_tokens=5)), (10, None, Usage(prompt_tokens=10)),
    (None, None, Usage()), (0, 5, Usage(completion_tokens=5)),
])
async def test_ollama_null_usage_defaults_to_zero(prompt, completion, expected):
    events = await stream_events(OllamaProvider, [{
        "message": {"content": "ok"}, "done": True,
        "prompt_eval_count": prompt, "eval_count": completion,
    }])
    assert events[-1].usage == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_class,chunks", [
    (GeminiProvider, [gemini_terminal({"promptTokenCount": 10, "candidatesTokenCount": None})]),
    (OllamaProvider, [{"message": {"content": "ok"}, "done": True,
                      "prompt_eval_count": None, "eval_count": 5}]),
    (AnthropicProvider, anthropic_chunks({"input_tokens": 10, "output_tokens": None},
                                        {"output_tokens": None})),
])
async def test_null_usage_does_not_lose_successful_runner_response(tmp_path, provider_class, chunks):
    response = response_for(provider_class, chunks)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: response)) as client:
        agent = AgentRunner(provider_class("fixture", client=client), session_store=SessionStore(tmp_path))
        assert await agent.run_turn_to_completion("Hello") == "ok"
    assert response.is_closed
    assert len(list(tmp_path.glob("*.jsonl"))) == 1
    assert SessionStore(tmp_path).load_session(agent.session_id)[1][-1].text == "ok"

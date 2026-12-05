"""ScriptedProvider replays fixed turns and records requests for assertions."""

from __future__ import annotations

import asyncio
import json

import pytest

from novakit import Agent, AgentConfig, AgentOptions
from novakit.events import AgentEvent
from novakit.llm import Done, Error, ReasoningDelta, TextDelta, ToolCall, ToolResult
from novakit.llm.tokenizer import estimate_tokens_by_type
from novakit.testing import ScriptedProvider, Turn
from novakit.tools import ToolRegistry, tool


async def drain(provider: ScriptedProvider, **kwargs: object) -> list:
    messages = kwargs.pop("messages", [])
    assert isinstance(messages, list)
    return [
        event
        async for event in provider.chat_stream(messages, **kwargs)  # type: ignore[arg-type]
    ]


@pytest.mark.asyncio
async def test_text_turn_streams_delta_then_done() -> None:
    events = await drain(ScriptedProvider([Turn.text("hello")]))

    assert events == [TextDelta(content="hello"), Done(content="hello")]


@pytest.mark.asyncio
async def test_single_tool_call_turn_encodes_json_arguments() -> None:
    events = await drain(ScriptedProvider([Turn.tool_call("read", {"x": 1})]))

    assert isinstance(events[0], ToolCall)
    assert events[0].id.startswith("call_scripted_")
    assert events[0].name == "read"
    assert json.loads(events[0].arguments) == {"x": 1}
    assert isinstance(events[1], Done)
    assert events[1].tool_calls == [events[0]]
    assert events[1].content == ""


@pytest.mark.asyncio
async def test_multi_tool_calls_share_one_done() -> None:
    provider = ScriptedProvider([Turn.tool_calls(("a", {"n": 1}), ("b", None))])
    events = await drain(provider)

    assert [type(event) for event in events] == [ToolCall, ToolCall, Done]
    assert [call.name for call in events[:2]] == ["a", "b"]
    assert json.loads(events[1].arguments) == {}
    assert events[0].id != events[1].id
    assert events[2].tool_calls == list(events[:2])


def test_tool_calls_requires_at_least_one_call() -> None:
    with pytest.raises(ValueError, match="at least one call"):
        Turn.tool_calls()


@pytest.mark.asyncio
async def test_error_turn_yields_error() -> None:
    events = await drain(ScriptedProvider([Turn.error("boom")]))

    assert events == [Error(message="boom")]


@pytest.mark.asyncio
async def test_reasoning_turn_streams_reasoning_then_text() -> None:
    events = await drain(
        ScriptedProvider([Turn.reasoning_then_text("let me think", "answer")])
    )

    assert events == [
        ReasoningDelta(content="let me think"),
        TextDelta(content="answer"),
        Done(content="answer"),
    ]


@pytest.mark.asyncio
async def test_requests_record_messages_tools_and_model() -> None:
    provider = ScriptedProvider([Turn.text("a"), Turn.text("b")])
    messages = [{"role": "user", "content": "hi"}]
    tools = [{"function": {"name": "read"}}]

    await drain(provider, messages=messages, model="m1", tools=tools)
    await drain(provider)

    assert [request.model for request in provider.requests] == ["m1", "gpt-4o"]
    assert provider.requests[0].tools == tools
    assert provider.requests[1].tools is None
    assert provider.requests[0].messages == [{"role": "user", "content": "hi"}]


@pytest.mark.asyncio
async def test_script_exhaustion_names_call_and_script_size() -> None:
    provider = ScriptedProvider([Turn.text("only")])
    await drain(provider)

    with pytest.raises(RuntimeError, match="model call #2"):
        await drain(provider)


@pytest.mark.asyncio
async def test_aborted_stream_ends_without_consuming_script() -> None:
    provider = ScriptedProvider([Turn.text("kept")])
    abort = asyncio.Event()
    abort.set()

    events = await drain(provider, abort_event=abort)

    assert events == [Done(content="", aborted=True)]
    assert provider.requests == []
    assert await drain(provider) == [
        TextDelta(content="kept"),
        Done(content="kept"),
    ]


@pytest.mark.asyncio
async def test_chat_returns_done_without_streaming() -> None:
    result = await ScriptedProvider([Turn.text("hi")]).chat([])

    assert result == Done(content="hi")


@pytest.mark.asyncio
async def test_chat_returns_error_turn() -> None:
    result = await ScriptedProvider([Turn.error("nope")]).chat([])

    assert isinstance(result, Error)
    assert result.message == "nope"


@pytest.mark.asyncio
async def test_chat_returns_tool_calls() -> None:
    provider = ScriptedProvider([Turn.tool_call("read", {"filePath": "a.txt"})])
    result = await provider.chat([], tools=[{"function": {"name": "read"}}])

    assert isinstance(result, Done)
    assert len(result.tool_calls or []) == 1
    assert len(provider.requests) == 1


@pytest.mark.asyncio
async def test_count_tokens_matches_tokenizer_heuristic() -> None:
    provider = ScriptedProvider([Turn.text("x")])

    assert await provider.count_tokens("") == 0
    assert await provider.count_tokens("abcd") == 1
    assert await provider.count_tokens("hello world") == estimate_tokens_by_type(
        "hello world"
    )


@pytest.mark.asyncio
async def test_agent_end_to_end_tool_round_trip() -> None:
    provider = ScriptedProvider(
        [
            Turn.tool_call("read", {"filePath": "a.txt"}),
            Turn.text("done"),
        ]
    )
    registry = ToolRegistry()

    @tool(
        name="read",
        parameters={
            "properties": {"filePath": {"type": "string"}},
            "required": ["filePath"],
        },
    )
    async def read(filePath: str) -> ToolResult:
        return ToolResult(content=f"contents of {filePath}")

    registry.register(read)
    agent = Agent(
        AgentConfig(model="test", max_iterations=3),
        provider,
        options=AgentOptions(tools=registry),
    )

    frames = [frame async for frame in agent.chat_stream("please read a.txt")]

    assert frames[-1][0] is AgentEvent.DONE
    assert frames[-1][1]["content"] == "done"
    assert len(provider.requests) == 2
    assert provider.requests[0].tools is not None
    assert [
        (message.role, message.content)
        for message in await agent.session.get_messages()
    ] == [
        ("user", "please read a.txt"),
        ("assistant", ""),
        ("tool", "contents of a.txt"),
        ("assistant", "done"),
    ]

"""Typed events (novakit.events.typed) and Agent.stream()."""

from __future__ import annotations

from collections.abc import AsyncGenerator

import pytest

from novakit import Agent, AgentConfig, AgentOptions
from novakit.events import (
    AgentEvent,
    AgentEventFrame,
    EventBus,
    done_payload,
    error_payload,
)
from novakit.events.typed import (
    LIFECYCLE_EVENTS,
    ApprovalHeartbeat,
    ApprovalRequired,
    ApprovalResult,
    CompactionEvent,
    Done,
    Error,
    RawEvent,
    ReasoningDelta,
    Retry,
    SessionStarted,
    TextDelta,
    ToolCallEvent,
    ToolInputDelta,
    ToolInputEnd,
    ToolInputError,
    ToolInputStart,
    ToolResultEvent,
    map_frame,
    typed_stream,
)
from novakit.llm import ToolCall, ToolResult
from novakit.llm.provider import (
    ToolInputDelta as LlmToolInputDelta,
)
from novakit.llm.provider import (
    ToolInputEnd as LlmToolInputEnd,
)
from novakit.llm.provider import (
    ToolInputError as LlmToolInputError,
)
from novakit.llm.provider import (
    ToolInputStart as LlmToolInputStart,
)
from novakit.testing import ScriptedProvider, Turn
from novakit.tools import ToolRegistry, tool


@tool(name="get_time", description="Return a canned time string.")
async def get_time() -> ToolResult:
    """Return a fixed time so the run stays deterministic."""
    return ToolResult(content="12:00")


def _agent(provider: ScriptedProvider) -> Agent:
    registry = ToolRegistry()
    registry.register(get_time)
    return Agent(
        AgentConfig(model="test", provider="test"),
        provider,
        options=AgentOptions(tools=registry),
    )


def test_events_package_import_regression() -> None:
    # Arrange/Act: the exact pre-package import line must keep working.
    from novakit.events import (
        AgentEvent as ReAgentEvent,
    )
    from novakit.events import (
        AgentEventFrame as ReAgentEventFrame,
    )
    from novakit.events import (
        EventBus as ReEventBus,
    )
    from novakit.events import (
        done_payload as re_done_payload,
    )
    from novakit.events import (
        error_payload as re_error_payload,
    )

    # Assert.
    assert ReAgentEvent is AgentEvent
    assert ReAgentEventFrame is AgentEventFrame
    assert ReEventBus is EventBus
    assert re_done_payload is done_payload
    assert re_error_payload is error_payload
    assert isinstance(map_frame(AgentEvent.TEXT_DELTA, "x"), TextDelta)


@pytest.mark.parametrize(
    "event",
    [
        AgentEvent.TURN_START,
        AgentEvent.TURN_END,
        AgentEvent.TEXT_START,
        AgentEvent.TEXT_END,
        AgentEvent.REASONING_START,
        AgentEvent.REASONING_END,
    ],
)
def test_map_frame_lifecycle_returns_none(event: AgentEvent) -> None:
    # Arrange/Act.
    assert (
        frozenset(
            {
                AgentEvent.TURN_START,
                AgentEvent.TURN_END,
                AgentEvent.TEXT_START,
                AgentEvent.TEXT_END,
                AgentEvent.REASONING_START,
                AgentEvent.REASONING_END,
            }
        )
        == LIFECYCLE_EVENTS
    )
    # Assert: every lifecycle frame maps to None.
    assert map_frame(event, {"turn": 1}) is None
    assert map_frame(event, None) is None


def test_map_frame_text_and_session() -> None:
    # Arrange/Act/Assert.
    assert map_frame(AgentEvent.SESSION, "s1") == SessionStarted(session_id="s1")
    assert map_frame(AgentEvent.TEXT_DELTA, "hi") == TextDelta(content="hi")
    assert map_frame(AgentEvent.REASONING_DELTA, "why") == ReasoningDelta(content="why")


def test_map_frame_tool_call_object_and_dict() -> None:
    # Arrange: the stream carries ToolCall objects; be lenient to dicts.
    call = ToolCall(id="c1", name="get_time", arguments="{}")
    # Act/Assert.
    assert map_frame(AgentEvent.TOOL_CALL, call) == ToolCallEvent(
        id="c1", name="get_time", arguments="{}"
    )
    assert map_frame(
        AgentEvent.TOOL_CALL, {"id": "c2", "name": "x", "arguments": "{}"}
    ) == ToolCallEvent(id="c2", name="x", arguments="{}")


def test_map_frame_tool_result_holds_result_object() -> None:
    # Arrange.
    result = ToolResult(content="12:00")
    # Act.
    typed = map_frame(
        AgentEvent.TOOL_RESULT,
        {"tool": "get_time", "tool_call_id": "c1", "result": result},
    )
    # Assert: the original result object passes through untouched.
    assert typed == ToolResultEvent(tool_call_id="c1", result=result)
    assert isinstance(typed, ToolResultEvent) and typed.result is result


def test_map_frame_approval_required_valid_and_empty_id() -> None:
    # Arrange: a payload the invoker would emit, and one with an empty id.
    good = {
        "id": "r1",
        "toolCallId": "c1",
        "toolName": "rm",
        "command": "rm -rf /",
    }
    bad = {"id": "", "command": "rm -rf /"}
    # Act.
    typed_good = map_frame(AgentEvent.APPROVAL_REQUIRED, good)
    typed_bad = map_frame(AgentEvent.APPROVAL_REQUIRED, bad)
    # Assert: valid payloads type fully; empty ids keep the raw dict.
    assert isinstance(typed_good, ApprovalRequired)
    assert typed_good.request is not None and typed_good.request.id == "r1"
    assert typed_good.request.tool_name == "rm"
    assert typed_good.payload == good
    assert isinstance(typed_bad, ApprovalRequired)
    assert typed_bad.request is None
    assert typed_bad.payload == bad


def test_map_frame_terminal_and_retry() -> None:
    # Arrange/Act/Assert.
    assert map_frame(AgentEvent.DONE, {"reason": "completed", "content": "hi"}) == Done(
        reason="completed", content="hi"
    )
    assert map_frame(AgentEvent.DONE, {"reason": "completed"}) == Done(
        reason="completed", content=None
    )
    assert map_frame(
        AgentEvent.ERROR, {"reason": "llm_error", "message": "boom"}
    ) == Error(reason="llm_error", message="boom")
    assert map_frame(
        AgentEvent.RETRY,
        {"attempt": 1, "total": 3, "wait_seconds": 2.5, "reason": "429"},
    ) == Retry(attempt=1, total=3, wait_seconds=2.5, reason="429")


def test_map_frame_tool_input_chunks() -> None:
    # Arrange/Act/Assert: chunk objects map field by field.
    assert map_frame(
        AgentEvent.TOOL_INPUT_START, LlmToolInputStart(id="c1", name="read")
    ) == ToolInputStart(id="c1", name="read")
    assert map_frame(
        AgentEvent.TOOL_INPUT_DELTA,
        LlmToolInputDelta(id="c1", name="read", delta='{"a"'),
    ) == ToolInputDelta(id="c1", name="read", delta='{"a"')
    assert map_frame(
        AgentEvent.TOOL_INPUT_END, LlmToolInputEnd(id="c1", name="read")
    ) == ToolInputEnd(id="c1", name="read")
    assert map_frame(
        AgentEvent.TOOL_INPUT_ERROR,
        LlmToolInputError(id="c1", name="read", raw="{bad"),
    ) == ToolInputError(id="c1", name="read", raw="{bad")


def test_map_frame_compaction_approval_and_raw() -> None:
    # Arrange/Act/Assert.
    payload = {"delta": "half"}
    typed = map_frame(AgentEvent.COMPACTION_DELTA, payload)
    assert typed == CompactionEvent(event=AgentEvent.COMPACTION_DELTA, data=payload)
    assert map_frame(AgentEvent.CONTEXT_UPDATE, payload) == CompactionEvent(
        event=AgentEvent.CONTEXT_UPDATE, data=payload
    )
    assert map_frame(
        AgentEvent.APPROVAL_RESULT, {"id": "r1", "approved": True}
    ) == ApprovalResult(approved=True, request_id="r1")
    assert map_frame(AgentEvent.APPROVAL_HEARTBEAT, None) == ApprovalHeartbeat()
    start = map_frame(AgentEvent.START, "hello")
    assert start == RawEvent(event=AgentEvent.START, data="hello")


@pytest.mark.asyncio
async def test_typed_stream_drops_lifecycle_by_default() -> None:
    # Arrange: a session, one lifecycle marker, content, and DONE.
    async def frames() -> AsyncGenerator[AgentEventFrame, None]:
        yield AgentEvent.SESSION, "s1"
        yield AgentEvent.TURN_START, {"turn": 1}
        yield AgentEvent.TEXT_DELTA, "hi"
        yield AgentEvent.DONE, {"reason": "completed", "content": "hi"}

    # Act.
    typed = [event async for event in typed_stream(frames())]
    # Assert: the marker drops; SESSION still surfaces as SessionStarted.
    assert [type(event) for event in typed] == [
        SessionStarted,
        TextDelta,
        Done,
    ]


@pytest.mark.asyncio
async def test_typed_stream_includes_lifecycle_when_opted_in() -> None:
    # Arrange: same frames as the default-drop case.
    async def frames() -> AsyncGenerator[AgentEventFrame, None]:
        yield AgentEvent.SESSION, "s1"
        yield AgentEvent.TURN_START, {"turn": 1}
        yield AgentEvent.TEXT_DELTA, "hi"
        yield AgentEvent.DONE, {"reason": "completed", "content": "hi"}

    # Act.
    typed = [event async for event in typed_stream(frames(), include_lifecycle=True)]
    # Assert: the marker surfaces as RawEvent; content mapping is unchanged.
    assert [type(event) for event in typed] == [
        SessionStarted,
        RawEvent,
        TextDelta,
        Done,
    ]
    assert typed[1] == RawEvent(event=AgentEvent.TURN_START, data={"turn": 1})


@pytest.mark.asyncio
async def test_stream_text_turn_types_and_lifecycle_switch() -> None:
    # Arrange: one reasoning-then-text turn.
    agent = _agent(ScriptedProvider([Turn.reasoning_then_text("why", "hi")]))
    # Act: default mode drops lifecycle markers.
    plain = [event async for event in agent.stream("go")]
    agent2 = _agent(ScriptedProvider([Turn.reasoning_then_text("why", "hi")]))
    full = [event async for event in agent2.stream("go", include_lifecycle=True)]
    # Assert: content frames map 1:1; lifecycle only appears when opted in.
    assert [type(event) for event in plain] == [
        SessionStarted,
        RawEvent,  # START carries the raw user input
        ReasoningDelta,
        TextDelta,
        Done,
    ]
    assert isinstance(plain[0], SessionStarted) and plain[0].session_id
    assert isinstance(plain[-1], Done) and plain[-1].reason == "completed"
    assert [type(event) for event in full] == [
        SessionStarted,
        RawEvent,  # START
        RawEvent,  # TURN_START
        RawEvent,  # REASONING_START
        ReasoningDelta,
        RawEvent,  # REASONING_END
        RawEvent,  # TEXT_START
        TextDelta,
        RawEvent,  # TEXT_END
        RawEvent,  # TURN_END
        Done,
    ]
    lifecycle = [event for event in full if type(event) is RawEvent][1:]
    assert [event.event for event in lifecycle] == [
        AgentEvent.TURN_START,
        AgentEvent.REASONING_START,
        AgentEvent.REASONING_END,
        AgentEvent.TEXT_START,
        AgentEvent.TEXT_END,
        AgentEvent.TURN_END,
    ]


@pytest.mark.asyncio
async def test_stream_tool_turn_and_done_consistency() -> None:
    # Arrange: a tool-call turn followed by a text answer.
    script = [Turn.tool_call("get_time", {}), Turn.text("The time is 12:00")]
    agent = _agent(ScriptedProvider(script))
    # Act.
    typed = [event async for event in agent.stream("What time is it?")]
    kinds = [type(event) for event in typed]
    # Assert: tool frames surface typed, in wire order.
    assert kinds == [
        SessionStarted,
        RawEvent,
        ToolCallEvent,
        ToolResultEvent,
        TextDelta,
        Done,
    ]
    call = typed[2]
    assert isinstance(call, ToolCallEvent) and call.name == "get_time"
    result = typed[3]
    assert isinstance(result, ToolResultEvent)
    assert result.tool_call_id == call.id
    assert result.result.content == "12:00" and result.result.success is True
    # Arrange: same script through chat_stream for the DONE comparison.
    agent2 = _agent(ScriptedProvider(script))
    done_payload_raw: dict = {}
    async for event, data in agent2.chat_stream("What time is it?"):
        if event is AgentEvent.DONE:
            done_payload_raw = data
    # Assert: stream's Done carries the identical reason and content.
    done = typed[-1]
    assert isinstance(done, Done)
    assert done.reason == done_payload_raw["reason"]
    assert done.content == done_payload_raw["content"]


@pytest.mark.asyncio
async def test_stream_error_turn_maps_error() -> None:
    # Arrange: a provider failure.
    agent = _agent(ScriptedProvider([Turn.error("boom")]))
    # Act.
    typed = [event async for event in agent.stream("go")]
    # Assert.
    assert [type(event) for event in typed] == [SessionStarted, RawEvent, Error]
    error = typed[-1]
    assert isinstance(error, Error)
    assert error.reason == "llm_error" and error.message == "boom"

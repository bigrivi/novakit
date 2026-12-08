"""poll_inbox steer port: completed turns absorb host-injected messages."""

from __future__ import annotations

import pytest

from novakit import Agent, AgentConfig, AgentOptions
from novakit.agent.ports import AgentPorts, InjectedMessage
from novakit.events import AgentEvent
from novakit.llm import ToolResult
from novakit.session.models import decode_display_text
from novakit.testing import ScriptedProvider, Turn
from novakit.tools import ToolRegistry, tool


@tool(name="ask_user", description="Ask the user for more input.")
async def ask_user() -> ToolResult:
    """Pause the turn waiting for user input."""
    return ToolResult(content="need more", requires_input=True)


@tool(name="echo", description="Echo text back.")
async def echo(text: str = "") -> ToolResult:
    """Return the given text unchanged."""
    return ToolResult(content=text or "echoed")


def _agent(provider: ScriptedProvider, **port_kwargs: object) -> Agent:
    registry = ToolRegistry()
    registry.register(ask_user)
    registry.register(echo)
    ports = AgentPorts(**port_kwargs) if port_kwargs else None
    return Agent(
        AgentConfig(model="test", max_iterations=4),
        provider,
        options=AgentOptions(tools=registry, ports=ports),
    )


@pytest.mark.asyncio
async def test_completed_with_injection_continues_loop() -> None:
    # Arrange: two scripted answers; the inbox returns one steer message once.
    provider = ScriptedProvider([Turn.text("first"), Turn.text("second")])
    seen_sessions: list[str] = []

    async def poll(session_id: str) -> list[InjectedMessage]:
        seen_sessions.append(session_id)
        if len(seen_sessions) > 1:
            return []
        return [InjectedMessage(content="follow up", display_text="shown")]

    agent = _agent(provider, poll_inbox=poll)
    bus: list = []
    agent.on(AgentEvent.STEER, lambda event, data=None: bus.append((event, data)))
    # Act.
    frames = [frame async for frame in agent.chat_stream("hello")]
    kinds = [event for event, _ in frames]
    # Assert: exactly one DONE at the very end; STEER splits the two turns.
    assert kinds == [
        AgentEvent.SESSION,
        AgentEvent.START,
        AgentEvent.TURN_START,
        AgentEvent.TEXT_START,
        AgentEvent.TEXT_DELTA,
        AgentEvent.TEXT_END,
        AgentEvent.TURN_END,
        AgentEvent.STEER,
        AgentEvent.TURN_START,
        AgentEvent.TEXT_START,
        AgentEvent.TEXT_DELTA,
        AgentEvent.TEXT_END,
        AgentEvent.TURN_END,
        AgentEvent.DONE,
    ]
    payload = frames[kinds.index(AgentEvent.STEER)][1]
    assert payload["count"] == 1
    assert payload["text"] == "follow up"
    assert payload["display_text"] == "shown"
    assert len(payload["message_ids"]) == 1
    assert payload["messages"] == [
        {
            "id": payload["message_ids"][0],
            "content": "follow up",
            "display_text": "shown",
        }
    ]
    assert len(bus) == 1 and bus[0][1] == payload
    # Assert: poll saw the request session; the second model call saw the
    # injected user message.
    assert seen_sessions == [frames[0][1], frames[0][1]]
    second_inputs = [
        message.content
        for message in provider.requests[1].messages
        if message.role == "user"
    ]
    assert "follow up" in second_inputs
    # Assert: the injected message was persisted as a steer user message.
    stored = await agent.session.get_messages()
    injected = [m for m in stored if m.content == "follow up"]
    assert len(injected) == 1
    assert injected[0].role == "user"
    assert injected[0].variant == "steer"
    assert decode_display_text(injected[0].data) == "shown"
    # Assert: the final DONE carries the second turn's answer.
    assert frames[-1][1] == {"reason": "completed", "content": "second"}


@pytest.mark.asyncio
async def test_empty_inbox_keeps_single_done_without_steer() -> None:
    # Arrange: completed turn with an inbox that has nothing to deliver.
    calls: list[str] = []

    async def poll(session_id: str) -> list[InjectedMessage]:
        calls.append(session_id)
        return []

    agent = _agent(ScriptedProvider([Turn.text("hi")]), poll_inbox=poll)
    # Act.
    frames = [frame async for frame in agent.chat_stream("hello")]
    # Assert: golden single-turn sequence, no STEER frame.
    assert [event for event, _ in frames] == [
        AgentEvent.SESSION,
        AgentEvent.START,
        AgentEvent.TURN_START,
        AgentEvent.TEXT_START,
        AgentEvent.TEXT_DELTA,
        AgentEvent.TEXT_END,
        AgentEvent.TURN_END,
        AgentEvent.DONE,
    ]
    assert frames[-1][1] == {"reason": "completed", "content": "hi"}
    assert calls == [frames[0][1]]


@pytest.mark.asyncio
async def test_requires_input_does_not_poll() -> None:
    # Arrange: tool pauses for user input; the inbox counts invocations.
    calls: list[str] = []

    async def poll(session_id: str) -> list[InjectedMessage]:
        calls.append(session_id)
        return [InjectedMessage(content="late")]

    agent = _agent(ScriptedProvider([Turn.tool_call("ask_user", {})]), poll_inbox=poll)
    # Act.
    frames = [frame async for frame in agent.chat_stream("go")]
    # Assert: DONE keeps the requires_input reason; the inbox was untouched.
    assert frames[-1][1]["reason"] == "requires_input"
    assert calls == []
    assert AgentEvent.STEER not in [event for event, _ in frames]


@pytest.mark.asyncio
async def test_abort_set_skips_poll() -> None:
    # Arrange: abort lands after the first turn via the TURN_END bus event.
    calls: list[str] = []

    async def poll(session_id: str) -> list[InjectedMessage]:
        calls.append(session_id)
        return [InjectedMessage(content="late")]

    agent = _agent(ScriptedProvider([Turn.text("hi")]), poll_inbox=poll)
    agent.on(AgentEvent.TURN_END, lambda event, data=None: agent.interrupt())
    # Act.
    frames = [frame async for frame in agent.chat_stream("hello")]
    # Assert: turn ended completed but the abort flag suppressed the poll.
    assert frames[-1][1] == {"reason": "completed", "content": "hi"}
    assert calls == []
    assert AgentEvent.STEER not in [event for event, _ in frames]


@pytest.mark.asyncio
async def test_poll_failure_fails_open_to_done() -> None:
    # Arrange: the inbox raises instead of answering.
    async def poll(session_id: str) -> list[InjectedMessage]:
        raise RuntimeError("inbox down")

    agent = _agent(ScriptedProvider([Turn.text("hi")]), poll_inbox=poll)
    # Act.
    frames = [frame async for frame in agent.chat_stream("hello")]
    # Assert: the request still ends normally with a single DONE.
    assert [event for event, _ in frames].count(AgentEvent.DONE) == 1
    assert frames[-1][1] == {"reason": "completed", "content": "hi"}
    assert AgentEvent.STEER not in [event for event, _ in frames]


@pytest.mark.asyncio
async def test_steer_lands_at_tool_turn_boundary() -> None:
    # Arrange: first turn calls a tool (no DONE), second answers with text.
    provider = ScriptedProvider(
        [Turn.tool_call("echo", {"text": "x"}), Turn.text("second")]
    )
    calls: list[str] = []

    async def poll(session_id: str) -> list[InjectedMessage]:
        calls.append(session_id)
        if len(calls) > 1:
            return []
        return [InjectedMessage(content="follow up", display_text="shown")]

    agent = _agent(provider, poll_inbox=poll)
    # Act.
    frames = [frame async for frame in agent.chat_stream("hello")]
    kinds = [event for event, _ in frames]
    # Assert: STEER lands between the tool turn and the second TURN_START,
    # before any DONE; exactly one DONE (completed) closes the request.
    steer_at = kinds.index(AgentEvent.STEER)
    second_turn_at = kinds.index(AgentEvent.TURN_START, steer_at)
    assert AgentEvent.TOOL_RESULT in kinds[:steer_at]
    assert steer_at < second_turn_at
    assert kinds.count(AgentEvent.DONE) == 1
    assert frames[-1][1] == {"reason": "completed", "content": "second"}
    # Assert: the second model call already saw the injected message.
    second_inputs = [
        message.content
        for message in provider.requests[1].messages
        if message.role == "user"
    ]
    assert "follow up" in second_inputs
    assert calls == [frames[0][1], frames[0][1]]

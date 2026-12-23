"""Concurrent streaming tool execution inside one model turn."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from dataclasses import dataclass

import pytest

from novakit import Agent, AgentOptions
from novakit.agent.ports import AgentPorts
from novakit.events import AgentEvent, AgentEventFrame
from novakit.llm import (
    ChatStreamEvent,
    Done,
    Error,
    LLMProvider,
    TextDelta,
    ToolCall,
    ToolResult,
)
from novakit.tools import DefaultToolBehavior, PreExecutionCheck, ToolRegistry, tool


@dataclass
class MinimalConfig:
    model: str = "test"
    provider: str = "test"
    max_iterations: int = 3
    reasoning_effort: str | None = None


class ScriptedProvider(LLMProvider):
    """Offline provider yielding scripted chunks per model turn."""

    def __init__(self, scripts: list[list[object]]) -> None:
        self._scripts = scripts
        self._index = 0

    async def chat(
        self,
        messages: list,
        model: str = "m",
        stream: bool = False,
        tools: list[dict] | None = None,
        **kwargs: object,
    ) -> Done:
        return Done(content="summary")

    async def chat_stream(
        self,
        messages: list,
        model: str = "m",
        tools: list[dict] | None = None,
        **kwargs: object,
    ) -> AsyncGenerator[ChatStreamEvent, None]:
        script = self._scripts[min(self._index, len(self._scripts) - 1)]
        self._index += 1
        for item in script:
            await asyncio.sleep(0)
            if callable(item):
                await item()
            else:
                yield item
        if not script or not isinstance(script[-1], Done):
            await asyncio.sleep(0)
            yield Done()

    async def count_tokens(self, text: str, model: str | None = None) -> int:
        return len(text)

    def get_max_tokens(self, model: str) -> int:
        return 128000


async def _collect(agent: Agent, text: str = "go") -> list[AgentEventFrame]:
    return [frame async for frame in agent.chat_stream(text)]


@pytest.mark.asyncio
async def test_tool_starts_before_the_model_stream_finishes() -> None:
    # Arrange: the provider waits for the tool to start before sending more.
    a_started = asyncio.Event()
    a_finished = asyncio.Event()
    registry = ToolRegistry()

    @tool(name="a", parameters={})
    async def a() -> ToolResult:
        a_started.set()
        a_finished.set()
        return ToolResult(content="A")

    @tool(name="b", parameters={})
    async def b() -> ToolResult:
        return ToolResult(content="B")

    registry.register(a, name="a")
    registry.register(b, name="b")

    async def wait_for_a() -> None:
        await asyncio.wait_for(a_started.wait(), timeout=1.0)

    provider = ScriptedProvider(
        [
            [
                ToolCall(id="c1", name="a", arguments="{}"),
                wait_for_a,
                ToolCall(id="c2", name="b", arguments="{}"),
                TextDelta(content="stream resumed"),
            ],
            [TextDelta(content="done")],
        ]
    )
    agent = Agent(
        MinimalConfig(max_iterations=3),
        provider,
        options=AgentOptions(tools=registry),
    )

    # Act
    frames = await asyncio.wait_for(_collect(agent), timeout=3.0)

    # Assert
    assert a_finished.is_set()
    events = [event for event, _ in frames]
    assert events.count(AgentEvent.TOOL_CALL) == 2
    assert events.count(AgentEvent.TOOL_RESULT) == 2
    assert frames[-1][0] is AgentEvent.DONE
    stored = await agent.session.get_messages()
    assert [(m.role, m.tool_call_id) for m in stored] == [
        ("user", None),
        ("assistant", None),
        ("tool", "c1"),
        ("tool", "c2"),
        ("assistant", None),
    ]
    assert stored[1].tool_calls is not None


@pytest.mark.asyncio
async def test_independent_tools_run_concurrently() -> None:
    # Arrange: each tool waits for the other to start, impossible if serial.
    both_started = asyncio.Event()
    started: set[str] = set()
    registry = ToolRegistry()

    async def rendezvous(name: str) -> ToolResult:
        started.add(name)
        if len(started) == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=1.0)
        return ToolResult(content=name)

    @tool(name="left", parameters={})
    async def left() -> ToolResult:
        return await rendezvous("left")

    @tool(name="right", parameters={})
    async def right() -> ToolResult:
        return await rendezvous("right")

    registry.register(left, name="left")
    registry.register(right, name="right")
    provider = ScriptedProvider(
        [
            [
                ToolCall(id="c1", name="left", arguments="{}"),
                ToolCall(id="c2", name="right", arguments="{}"),
            ],
            [TextDelta(content="done")],
        ]
    )
    agent = Agent(
        MinimalConfig(max_iterations=3),
        provider,
        options=AgentOptions(tools=registry),
    )

    # Act
    frames = await asyncio.wait_for(_collect(agent), timeout=3.0)

    # Assert
    results = [
        data["tool_call_id"]
        for event, data in frames
        if event is AgentEvent.TOOL_RESULT
    ]
    assert set(results) == {"c1", "c2"}


@pytest.mark.asyncio
async def test_non_concurrent_safe_tools_do_not_overlap() -> None:
    # Arrange: count overlapping executions of exclusive tools.
    active = 0
    peak = 0
    registry = ToolRegistry()

    async def work() -> ToolResult:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.02)
        active -= 1
        return ToolResult(content="ok")

    @tool(name="exclusive", parameters={}, concurrent_safe=False)
    async def exclusive() -> ToolResult:
        return await work()

    registry.register(exclusive, name="exclusive")
    provider = ScriptedProvider(
        [
            [
                ToolCall(id="c1", name="exclusive", arguments="{}"),
                ToolCall(id="c2", name="exclusive", arguments="{}"),
            ],
            [TextDelta(content="done")],
        ]
    )
    agent = Agent(
        MinimalConfig(max_iterations=3),
        provider,
        options=AgentOptions(tools=registry),
    )

    # Act
    await asyncio.wait_for(_collect(agent), timeout=3.0)

    # Assert
    assert peak == 1


@pytest.mark.asyncio
async def test_tool_results_persist_in_declaration_order() -> None:
    # Arrange: second call finishes first, but rows keep model order.
    b_finished = asyncio.Event()
    completion: list[str] = []
    registry = ToolRegistry()

    @tool(name="first", parameters={})
    async def first() -> ToolResult:
        await asyncio.wait_for(b_finished.wait(), timeout=1.0)
        completion.append("first")
        return ToolResult(content="first result")

    @tool(name="second", parameters={})
    async def second() -> ToolResult:
        completion.append("second")
        b_finished.set()
        return ToolResult(content="second result")

    registry.register(first, name="first")
    registry.register(second, name="second")
    provider = ScriptedProvider(
        [
            [
                ToolCall(id="c1", name="first", arguments="{}"),
                ToolCall(id="c2", name="second", arguments="{}"),
            ],
            [TextDelta(content="done")],
        ]
    )
    agent = Agent(
        MinimalConfig(max_iterations=3),
        provider,
        options=AgentOptions(tools=registry),
    )

    # Act
    frames = await asyncio.wait_for(_collect(agent), timeout=3.0)

    # Assert: completion order differs from persisted order.
    assert completion == ["second", "first"]
    result_order = [
        data["tool_call_id"]
        for event, data in frames
        if event is AgentEvent.TOOL_RESULT
    ]
    assert set(result_order) == {"c1", "c2"}
    stored = await agent.session.get_messages()
    assert [(m.role, m.tool_call_id) for m in stored] == [
        ("user", None),
        ("assistant", None),
        ("tool", "c1"),
        ("tool", "c2"),
        ("assistant", None),
    ]
    assert stored[1].tool_calls is not None
    assert [call["id"] for call in stored[1].tool_calls] == ["c1", "c2"]
    assert [m.content for m in stored[2:4]] == ["first result", "second result"]


@pytest.mark.asyncio
async def test_stream_error_cancels_in_flight_tool_and_persists_pair() -> None:
    # Arrange: provider fails after announcing a long-running tool.
    started = asyncio.Event()
    registry = ToolRegistry()

    @tool(name="slow", parameters={})
    async def slow() -> ToolResult:
        started.set()
        await asyncio.Event().wait()
        return ToolResult(content="never")

    registry.register(slow, name="slow")

    async def wait_started() -> None:
        await asyncio.wait_for(started.wait(), timeout=1.0)

    provider = ScriptedProvider(
        [
            [
                ToolCall(id="c1", name="slow", arguments="{}"),
                wait_started,
                Error(message="stream broke"),
            ]
        ]
    )
    agent = Agent(
        MinimalConfig(max_iterations=1),
        provider,
        options=AgentOptions(tools=registry),
    )

    # Act
    frames = await asyncio.wait_for(_collect(agent), timeout=3.0)

    # Assert
    assert frames[-1][0] is AgentEvent.ERROR
    stored = await agent.session.get_messages()
    assert [(m.role, m.content) for m in stored] == [
        ("user", "go"),
        ("assistant", ""),
        ("tool", "Tool call cancelled by user."),
    ]
    assert stored[1].tool_calls is not None
    assert stored[1].tool_calls[0]["id"] == "c1"
    assert stored[1].error == "stream broke"
    assert stored[2].tool_call_id == "c1"


@pytest.mark.asyncio
async def test_interrupt_cancels_active_tool_and_keeps_pairing() -> None:
    # Arrange: interrupt when the call is announced.
    registry = ToolRegistry()

    @tool(name="slow", parameters={})
    async def slow() -> ToolResult:
        await asyncio.Event().wait()
        return ToolResult(content="never")

    registry.register(slow, name="slow")
    provider = ScriptedProvider(
        [
            [ToolCall(id="c1", name="slow", arguments="{}")],
            [TextDelta(content="should not run")],
        ]
    )
    agent = Agent(
        MinimalConfig(max_iterations=3),
        provider,
        options=AgentOptions(tools=registry),
    )

    # Act
    frames: list[AgentEventFrame] = []
    async for event, data in agent.chat_stream("go"):
        frames.append((event, data))
        if event is AgentEvent.TOOL_CALL:
            agent.interrupt()

    # Assert
    assert frames[-1][0] is AgentEvent.DONE
    assert frames[-1][1]["reason"] == "stopped"
    stored = await agent.session.get_messages()
    assert [(m.role, m.tool_call_id) for m in stored] == [
        ("user", None),
        ("assistant", None),
        ("tool", "c1"),
    ]
    assert stored[1].tool_calls is not None
    assert stored[2].content == "Tool call cancelled by user."


@pytest.mark.asyncio
async def test_batched_done_tool_calls_run_and_deduplicate() -> None:
    # Arrange: Done repeats the same call and carries a second call only there.
    calls: list[str] = []
    registry = ToolRegistry()

    @tool(name="echo", parameters={})
    async def echo() -> ToolResult:
        calls.append("echo")
        return ToolResult(content="ok")

    registry.register(echo, name="echo")
    provider = ScriptedProvider(
        [
            [
                ToolCall(id="c1", name="echo", arguments="{}"),
                Done(tool_calls=[ToolCall(id="c1", name="echo", arguments="{}")]),
            ],
            [Done(tool_calls=[ToolCall(id="c2", name="echo", arguments="{}")])],
            [TextDelta(content="done")],
        ]
    )
    agent = Agent(
        MinimalConfig(max_iterations=4),
        provider,
        options=AgentOptions(tools=registry),
    )

    # Act
    frames = await asyncio.wait_for(_collect(agent), timeout=3.0)

    # Assert
    assert calls == ["echo", "echo"]
    assert sum(1 for event, _ in frames if event is AgentEvent.TOOL_CALL) == 2
    assert sum(1 for event, _ in frames if event is AgentEvent.TOOL_RESULT) == 2
    stored = await agent.session.get_messages()
    assistant_calls = [
        call["id"]
        for message in stored
        if message.role == "assistant" and message.tool_calls
        for call in message.tool_calls
    ]
    assert assistant_calls == ["c1", "c2"]


class _ExplodingBehavior(DefaultToolBehavior):
    async def before_execute(self, args: dict, ctx: object) -> PreExecutionCheck:
        raise RuntimeError("behavior exploded")


@pytest.mark.asyncio
async def test_unexpected_worker_exception_becomes_tool_result() -> None:
    # Arrange: before_execute raises before the invoker emits a result.
    registry = ToolRegistry()

    @tool(name="explode", parameters={})
    async def explode() -> ToolResult:
        return ToolResult(content="never")

    registry.register(explode, name="explode")
    registry.set_behavior("explode", _ExplodingBehavior())
    provider = ScriptedProvider(
        [
            [ToolCall(id="c1", name="explode", arguments="{}")],
            [TextDelta(content="done")],
        ]
    )
    agent = Agent(
        MinimalConfig(max_iterations=3),
        provider,
        options=AgentOptions(tools=registry),
    )

    # Act
    frames = await asyncio.wait_for(_collect(agent), timeout=3.0)

    # Assert
    results = [
        (data["tool_call_id"], data["result"].success, data["result"].content)
        for event, data in frames
        if event is AgentEvent.TOOL_RESULT
    ]
    assert results == [("c1", False, "Tool error: behavior exploded")]
    stored = await agent.session.get_messages()
    assert [(m.role, m.content) for m in stored] == [
        ("user", "go"),
        ("assistant", ""),
        ("tool", "Tool error: behavior exploded"),
        ("assistant", "done"),
    ]
    assert stored[2].error == "Tool error: behavior exploded"


@pytest.mark.asyncio
async def test_invalid_tool_arguments_are_skipped_without_dispatch() -> None:
    # Arrange: malformed complete call should be dropped before announce.
    registry = ToolRegistry()

    @tool(name="probe_invalid", parameters={})
    async def probe_invalid() -> ToolResult:
        return ToolResult(content="ok")

    registry.register(probe_invalid, name="probe_invalid")
    provider = ScriptedProvider(
        [
            [ToolCall(id="bad", name="probe_invalid", arguments="{bad")],
            [TextDelta(content="done")],
        ]
    )
    agent = Agent(
        MinimalConfig(max_iterations=3),
        provider,
        options=AgentOptions(tools=registry),
    )

    # Act
    frames = await asyncio.wait_for(_collect(agent), timeout=3.0)

    # Assert
    assert not any(event is AgentEvent.TOOL_CALL for event, _ in frames)
    assert not any(event is AgentEvent.TOOL_RESULT for event, _ in frames)
    assert frames[-1] == (
        AgentEvent.DONE,
        {"reason": "completed", "content": ""},
    )
    stored = await agent.session.get_messages()
    assert [(m.role, m.content) for m in stored] == [
        ("user", "go"),
        ("assistant", ""),
    ]
    assert stored[1].tool_calls is None


@pytest.mark.asyncio
async def test_exclusive_tool_barriers_later_concurrent_calls() -> None:
    # Arrange: an active call, then an exclusive call, then another call.
    order: list[str] = []
    registry = ToolRegistry()

    @tool(name="a", parameters={})
    async def a() -> ToolResult:
        order.append("a-start")
        await asyncio.sleep(0.03)
        order.append("a-end")
        return ToolResult(content="a")

    @tool(name="b", parameters={}, concurrent_safe=False)
    async def b() -> ToolResult:
        order.append("b")
        return ToolResult(content="b")

    @tool(name="c", parameters={})
    async def c() -> ToolResult:
        order.append("c")
        return ToolResult(content="c")

    registry.register(a, name="a")
    registry.register(b, name="b")
    registry.register(c, name="c")
    provider = ScriptedProvider(
        [
            [
                ToolCall(id="c1", name="a", arguments="{}"),
                ToolCall(id="c2", name="b", arguments="{}"),
                ToolCall(id="c3", name="c", arguments="{}"),
            ],
            [TextDelta(content="done")],
        ]
    )
    agent = Agent(
        MinimalConfig(max_iterations=3),
        provider,
        options=AgentOptions(tools=registry),
    )

    # Act
    await asyncio.wait_for(_collect(agent), timeout=3.0)

    # Assert
    assert order == ["a-start", "a-end", "b", "c"]


@pytest.mark.asyncio
async def test_interrupt_after_tool_result_persists_pair_and_stops() -> None:
    # Arrange: interrupt after the tool result frame arrives.
    registry = ToolRegistry()

    @tool(name="echo", parameters={})
    async def echo() -> ToolResult:
        return ToolResult(content="ok")

    registry.register(echo, name="echo")
    provider = ScriptedProvider(
        [
            [ToolCall(id="c1", name="echo", arguments="{}")],
            [TextDelta(content="should not run")],
        ]
    )
    agent = Agent(
        MinimalConfig(max_iterations=3),
        provider,
        options=AgentOptions(tools=registry),
    )

    # Act
    frames: list[AgentEventFrame] = []
    async for event, data in agent.chat_stream("go"):
        frames.append((event, data))
        if event is AgentEvent.TOOL_RESULT:
            agent.interrupt()

    # Assert
    assert frames[-1][0] is AgentEvent.DONE
    assert frames[-1][1]["reason"] == "stopped"
    assert not any(
        event is AgentEvent.TEXT_DELTA and data == "should not run"
        for event, data in frames
    )
    stored = await agent.session.get_messages()
    assert [(m.role, m.content) for m in stored] == [
        ("user", "go"),
        ("assistant", ""),
        ("tool", "ok"),
    ]


@pytest.mark.asyncio
async def test_closing_the_stream_cancels_active_workers() -> None:
    # Arrange: a tool that never finishes; close the generator after announce.
    started = asyncio.Event()
    registry = ToolRegistry()

    @tool(name="slow", parameters={})
    async def slow() -> ToolResult:
        started.set()
        await asyncio.Event().wait()
        return ToolResult(content="never")

    registry.register(slow, name="slow")
    provider = ScriptedProvider(
        [
            [ToolCall(id="c1", name="slow", arguments="{}")],
            [TextDelta(content="never")],
        ]
    )
    agent = Agent(
        MinimalConfig(max_iterations=2),
        provider,
        options=AgentOptions(tools=registry),
    )

    # Act
    stream = agent.chat_stream("go")
    try:
        while True:
            event, _data = await anext(stream)
            if event is AgentEvent.TOOL_CALL:
                break
        await asyncio.wait_for(stream.aclose(), timeout=1.0)
        await asyncio.sleep(0.01)
    finally:
        await stream.aclose()

    # Assert
    assert started.is_set()


@pytest.mark.asyncio
async def test_serial_invoke_tools_helper_and_valid_filter_still_work() -> None:
    # Arrange: direct coverage of the sequential compatibility helper.
    registry = ToolRegistry()

    @tool(name="echo", parameters={})
    async def echo() -> ToolResult:
        return ToolResult(content="ok")

    registry.register(echo, name="echo")
    agent = Agent(
        MinimalConfig(max_iterations=2),
        ScriptedProvider([[TextDelta(content="unused")]]),
        options=AgentOptions(tools=registry),
    )
    await agent.session_service.resolve_session(None, "hi", None)
    calls = [ToolCall(id="c1", name="echo", arguments="{}")]

    # Act
    assert len(agent._executable_tool_calls(calls, 1)) == 1
    frames = [
        frame async for frame in agent._invoke_tools(calls, group_id="g", turn_count=1)
    ]

    # Assert
    assert any(event is AgentEvent.TOOL_RESULT for event, _ in frames)


def _overlap_registry(
    name: str, *, concurrent_safe: bool, events: dict
) -> ToolRegistry:
    registry = ToolRegistry()

    @tool(name=name, parameters={}, concurrent_safe=concurrent_safe)
    async def work() -> ToolResult:
        events["active"] += 1
        events["peak"] = max(events["peak"], events["active"])
        await asyncio.sleep(0.02)
        events["active"] -= 1
        return ToolResult(content="ok")

    registry.register(work, name=name)
    return registry


def _limited_provider(name: str, count: int) -> ScriptedProvider:
    return ScriptedProvider(
        [
            [ToolCall(id=f"c{i + 1}", name=name, arguments="{}") for i in range(count)],
            [TextDelta(content="done")],
        ]
    )


@pytest.mark.asyncio
async def test_max_tool_concurrency_one_serializes_safe_tools() -> None:
    # Arrange: tool allows overlap, host bound of 1 forbids it.
    events = {"active": 0, "peak": 0}
    registry = _overlap_registry("capped_one", concurrent_safe=True, events=events)
    agent = Agent(
        MinimalConfig(max_iterations=3),
        _limited_provider("capped_one", 2),
        options=AgentOptions(
            tools=registry,
            ports=AgentPorts(max_tool_concurrency=1),
        ),
    )

    # Act
    await asyncio.wait_for(_collect(agent), timeout=3.0)

    # Assert
    assert events["peak"] == 1


@pytest.mark.asyncio
async def test_max_tool_concurrency_two_allows_two_in_flight() -> None:
    # Arrange: three safe calls, bound of two.
    events = {"active": 0, "peak": 0}
    registry = _overlap_registry("capped_two", concurrent_safe=True, events=events)
    agent = Agent(
        MinimalConfig(max_iterations=3),
        _limited_provider("capped_two", 3),
        options=AgentOptions(
            tools=registry,
            ports=AgentPorts(max_tool_concurrency=2),
        ),
    )

    # Act
    await asyncio.wait_for(_collect(agent), timeout=3.0)

    # Assert
    assert events["peak"] == 2


def test_max_tool_concurrency_below_one_is_rejected() -> None:
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match="max_tool_concurrency"):
        Agent(
            MinimalConfig(max_iterations=1),
            ScriptedProvider([[TextDelta(content="x")]]),
            options=AgentOptions(ports=AgentPorts(max_tool_concurrency=0)),
        )


@pytest.mark.asyncio
async def test_requires_input_cancels_calls_waiting_behind_it() -> None:
    # Arrange: an exclusive ask tool first, a safe edit-like call behind it.
    edit_ran = False
    registry = ToolRegistry()

    @tool(name="ask_first", parameters={}, concurrent_safe=False)
    async def ask_first() -> ToolResult:
        return ToolResult(content="need input", requires_input=True)

    @tool(name="edit_after", parameters={})
    async def edit_after() -> ToolResult:
        nonlocal edit_ran
        edit_ran = True
        return ToolResult(content="edited")

    registry.register(ask_first, name="ask_first")
    registry.register(edit_after, name="edit_after")
    provider = ScriptedProvider(
        [
            [
                ToolCall(id="c1", name="ask_first", arguments="{}"),
                ToolCall(id="c2", name="edit_after", arguments="{}"),
            ],
            [TextDelta(content="should not run")],
        ]
    )
    agent = Agent(
        MinimalConfig(max_iterations=3),
        provider,
        options=AgentOptions(tools=registry),
    )

    # Act
    frames = await asyncio.wait_for(_collect(agent), timeout=3.0)

    # Assert: the waiting call is answered cancelled, never executed, and
    # the turn pauses for input instead of continuing.
    assert edit_ran is False
    assert frames[-1][0] is AgentEvent.DONE
    assert frames[-1][1]["reason"] == "requires_input"
    results = {
        data["tool_call_id"]: data["result"]
        for event, data in frames
        if event is AgentEvent.TOOL_RESULT
    }
    assert results["c1"].requires_input is True
    assert results["c2"].success is False
    assert results["c2"].content == "Tool call cancelled by user."
    stored = await agent.session.get_messages()
    assert [(m.role, m.tool_call_id) for m in stored] == [
        ("user", None),
        ("assistant", None),
        ("tool", "c1"),
        ("tool", "c2"),
    ]
    assert stored[3].content == "Tool call cancelled by user."

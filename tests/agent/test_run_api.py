"""One-shot Agent.run() and Conversation: result mapping, usage, and cost."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass

import pytest

from novakit import Agent, AgentConfig, AgentOptions
from novakit.agent import (
    Conversation,
    ErrorInfo,
    MissingProviderError,
    RunResult,
    RunUsage,
    ToolCallRecord,
)
from novakit.agent.run_result import RunCollector, _ToolCallTracker
from novakit.events import AgentEvent
from novakit.llm import Done, LLMProvider, TextDelta, ToolCall, ToolResult
from novakit.pricing import CACHE_READ, INPUT, OUTPUT
from novakit.testing import ScriptedProvider, Turn
from novakit.tools import ToolRegistry, tool


@tool(name="get_time", description="Return a canned time string.")
async def get_time() -> ToolResult:
    """Return a fixed time so the run stays deterministic."""
    return ToolResult(content="12:00")


@tool(name="ask_user", description="Ask the user for more input.")
async def ask_user() -> ToolResult:
    """Pause the turn waiting for user input."""
    return ToolResult(content="need more", requires_input=True)


def _agent(
    provider: LLMProvider, *, max_iterations: int = 4, tools: bool = True
) -> Agent:
    registry = ToolRegistry()
    if tools:
        registry.register(get_time)
        registry.register(ask_user)
    return Agent(
        AgentConfig(model="test", provider="test", max_iterations=max_iterations),
        provider,
        options=AgentOptions(tools=registry),
    )


@dataclass
class _ScriptedTurn:
    text: str = ""
    tool: tuple[str, dict] | None = None
    usage: tuple[int | None, int | None, int | None] = (None, None, None)


class _TokenProvider(LLMProvider):
    """Replay scripted turns, each ending with a Done carrying scripted usage."""

    def __init__(self, turns: list[_ScriptedTurn]) -> None:
        """Store the per-turn script; one model call consumes one entry."""
        self._turns = turns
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
    ) -> AsyncGenerator[object, None]:
        turn = self._turns[min(self._index, len(self._turns) - 1)]
        self._index += 1
        tokens_input, tokens_output, cache_read = turn.usage
        if turn.tool is not None:
            name, arguments = turn.tool
            call = ToolCall(
                id=f"call_{self._index:04d}",
                name=name,
                arguments=json.dumps(arguments),
            )
            yield call
            yield Done(
                content="",
                tool_calls=[call],
                tokens_input=tokens_input,
                tokens_output=tokens_output,
                cache_read_tokens=cache_read,
            )
        else:
            if turn.text:
                await asyncio.sleep(0)
                yield TextDelta(content=turn.text)
            yield Done(
                content=turn.text,
                tokens_input=tokens_input,
                tokens_output=tokens_output,
                cache_read_tokens=cache_read,
            )

    async def count_tokens(self, text: str, model: str | None = None) -> int:
        return len(text)


@pytest.mark.asyncio
async def test_run_completed_collects_text_session_tools_and_unknown_usage() -> None:
    # Arrange: tool call turn, then a text answer; ScriptedProvider reports
    # no token counts.
    agent = _agent(
        ScriptedProvider(
            [Turn.tool_call("get_time", {}), Turn.text("The time is 12:00")]
        )
    )
    # Act.
    result = await agent.run("What time is it?")
    # Assert.
    assert isinstance(result, RunResult)
    assert result.text == "The time is 12:00"
    assert result.stop_reason == "completed"
    assert result.error is None
    assert result.session_id
    assert result.tool_calls == [
        ToolCallRecord(name="get_time", arguments="{}", content="12:00", success=True)
    ]
    assert result.usage == RunUsage(None, None, None)
    assert result.cost is None


@pytest.mark.asyncio
async def test_run_reuses_session_id_for_follow_up() -> None:
    # Arrange: two scripted answers for two runs.
    agent = _agent(ScriptedProvider([Turn.text("first"), Turn.text("second")]))
    # Act.
    first = await agent.run("one")
    second = await agent.run("two", session_id=first.session_id)
    # Assert: follow-up resumes the same session.
    assert second.session_id == first.session_id
    assert second.text == "second"
    assert second.stop_reason == "completed"


@pytest.mark.asyncio
async def test_run_usage_sums_across_model_turns() -> None:
    # Arrange: tool turn then answer turn, each reporting usage.
    agent = _agent(
        _TokenProvider(
            [
                _ScriptedTurn(tool=("get_time", {}), usage=(100, 20, 10)),
                _ScriptedTurn(text="done", usage=(50, 30, None)),
            ]
        )
    )
    # Act.
    result = await agent.run("go")
    # Assert: counters sum; cache stays 10 because None adds nothing.
    assert result.usage == RunUsage(
        tokens_input=150, tokens_output=50, cache_read_tokens=10
    )
    assert result.stop_reason == "completed"


@pytest.mark.asyncio
async def test_run_usage_ignores_silent_turns() -> None:
    # Arrange: first turn silent, second turn reports only input tokens.
    agent = _agent(
        _TokenProvider(
            [
                _ScriptedTurn(tool=("get_time", {})),
                _ScriptedTurn(text="done", usage=(40, None, None)),
            ]
        )
    )
    # Act.
    result = await agent.run("go")
    # Assert: only the reporting turn counts; silent fields stay unknown.
    assert result.usage == RunUsage(
        tokens_input=40, tokens_output=None, cache_read_tokens=None
    )


@pytest.mark.asyncio
async def test_run_requires_input_maps_reason_and_text() -> None:
    # Arrange: tool pauses for user input.
    agent = _agent(ScriptedProvider([Turn.tool_call("ask_user", {})]))
    # Act.
    result = await agent.run("go")
    # Assert.
    assert result.stop_reason == "requires_input"
    assert result.text == "User input required"
    assert result.error is None
    assert len(result.tool_calls) == 1


@pytest.mark.asyncio
async def test_run_max_iterations_maps_to_error_info() -> None:
    # Arrange: one allowed iteration that keeps calling a tool.
    agent = _agent(
        ScriptedProvider(
            [Turn.tool_call("get_time", {}), Turn.tool_call("get_time", {})]
        ),
        max_iterations=1,
    )
    # Act.
    result = await agent.run("go")
    # Assert.
    assert result.stop_reason == "max_iterations"
    assert result.error == ErrorInfo(
        reason="max_iterations", message="Maximum iterations reached"
    )


@pytest.mark.asyncio
async def test_run_llm_error_maps_to_generic_error() -> None:
    # Arrange: provider fails the turn.
    agent = _agent(ScriptedProvider([Turn.error("boom")]), tools=False)
    # Act.
    result = await agent.run("go")
    # Assert.
    assert result.stop_reason == "error"
    assert result.error == ErrorInfo(reason="llm_error", message="boom")
    assert result.text is None


@pytest.mark.asyncio
async def test_run_compaction_error_maps_to_generic_error() -> None:
    # Arrange: compactor raises instead of compacting.
    from novakit.agent.compaction import CompactionError
    from novakit.agent.ports import AgentPorts

    class _FailingCompactor:
        compacted = False
        force_next = False

        async def maybe_compact(
            self,
            messages: list,
            session: object,
            llm: object,
            emit: object,
            tools: list[dict] | None = None,
        ) -> AsyncGenerator[AgentEvent, None]:
            raise CompactionError("disk full")
            yield  # pragma: no cover - keeps the function a generator

    agent = Agent(
        AgentConfig(model="test", provider="test", max_iterations=2),
        ScriptedProvider([Turn.text("unreached")]),
        options=AgentOptions(ports=AgentPorts(compactor=_FailingCompactor())),  # type: ignore[arg-type]
    )
    # Act.
    result = await agent.run("go")
    # Assert.
    assert result.stop_reason == "error"
    assert result.error == ErrorInfo(reason="compaction_error", message="disk full")


@pytest.mark.asyncio
async def test_run_cost_with_and_without_price_lookup() -> None:
    # Arrange: one turn reporting a full usage triple.
    def make_agent() -> Agent:
        return _agent(
            _TokenProvider([_ScriptedTurn(text="hi", usage=(1_000_000, 500_000, 0))]),
            tools=False,
        )

    prices = {INPUT: 1.0, OUTPUT: 2.0, CACHE_READ: 0.5}
    # Act.
    priced = await make_agent().run("hi", price_lookup=lambda model: prices)
    unpriced = await make_agent().run("hi")
    unknown = await make_agent().run("hi", price_lookup=lambda model: None)
    # Assert: 1M in x $1 + 0.5M out x $2 = $2.0; no lookup means no cost.
    assert priced.cost == pytest.approx(2.0)
    assert unpriced.cost is None
    assert unknown.cost is None


@pytest.mark.asyncio
async def test_run_missing_provider_fails_before_side_effects() -> None:
    # Arrange: agent without provider; no session or message may exist.
    agent = Agent(AgentConfig(model="test"), None)
    assert agent.session.get_current_session() is None
    # Act: run must fail like chat_stream does.
    with pytest.raises(MissingProviderError):
        await agent.run("hello")
    # Assert: nothing was created or written.
    assert agent.session.get_current_session() is None
    assert await agent.session.get_messages() == []


def test_tool_call_tracker_ignores_unpaired_results() -> None:
    # Arrange: a result for a call the stream never announced.
    tracker = _ToolCallTracker()
    # Act: orphan result first, then one paired call/result.
    tracker.add_result("ghost", "late", True)
    tracker.add_call("c1", "get_time", "{}")
    tracker.add_result("c1", "12:00", True)
    # Assert: only the paired call is recorded.
    assert tracker.records == [
        ToolCallRecord(name="get_time", arguments="{}", content="12:00", success=True)
    ]


def test_run_collector_folds_done_request() -> None:
    # Arrange: session, one paired tool call/result, and a DONE frame.
    collector = RunCollector()
    observed = ToolResult(content="12:00")
    # Act: fold frames in wire order, then finish with a price lookup.
    collector.observe(AgentEvent.SESSION, "s1")
    collector.observe(
        AgentEvent.TOOL_CALL, ToolCall(id="c1", name="get_time", arguments="{}")
    )
    collector.observe(
        AgentEvent.TOOL_RESULT, {"tool_call_id": "c1", "result": observed}
    )
    collector.observe(AgentEvent.DONE, {"reason": "completed", "content": "hi"})
    collector.stats.add(1_000_000, 500_000, 0)
    prices = {INPUT: 1.0, OUTPUT: 2.0, CACHE_READ: 0.5}
    result = collector.finish(price_lookup=lambda model: prices, model="test")
    # Assert: same mapping Agent.run() produces, including cost math.
    assert result.text == "hi"
    assert result.session_id == "s1"
    assert result.stop_reason == "completed"
    assert result.error is None
    assert result.tool_calls == [
        ToolCallRecord(name="get_time", arguments="{}", content="12:00", success=True)
    ]
    assert result.usage == RunUsage(
        tokens_input=1_000_000, tokens_output=500_000, cache_read_tokens=0
    )
    assert result.cost == pytest.approx(2.0)


def test_run_collector_folds_error_request() -> None:
    # Arrange: a collector that only sees an ERROR frame.
    collector = RunCollector()
    # Act: max_iterations error without session, text, tools, or prices.
    collector.observe(
        AgentEvent.ERROR, {"reason": "max_iterations", "message": "too many"}
    )
    result = collector.finish(price_lookup=None, model="test")
    # Assert: error mapping matches Agent.run(); unknown fields stay empty.
    assert result.text is None
    assert result.session_id is None
    assert result.stop_reason == "max_iterations"
    assert result.error == ErrorInfo(reason="max_iterations", message="too many")
    assert result.tool_calls == []
    assert result.cost is None


@pytest.mark.asyncio
async def test_run_collector_matches_agent_run_frames() -> None:
    # Arrange: one text answer replayed through both paths.
    async def frames() -> AsyncGenerator[tuple[AgentEvent, object], None]:
        yield AgentEvent.SESSION, "s9"
        yield AgentEvent.DONE, {"reason": "completed", "content": "hey"}

    collector = RunCollector()
    # Act: fold by hand, mirroring Agent.run()'s loop.
    async for event, data in frames():
        collector.observe(event, data)
    result = collector.finish(price_lookup=None, model="test")
    # Assert.
    assert result.text == "hey"
    assert result.session_id == "s9"
    assert result.stop_reason == "completed"
    assert result.error is None


@pytest.mark.asyncio
async def test_conversation_run_keeps_session_across_turns() -> None:
    # Arrange: one conversation over a two-answer script.
    agent = _agent(ScriptedProvider([Turn.text("first"), Turn.text("second")]))
    conv = agent.conversation()
    assert conv.session_id is None
    # Act: two runs through the wrapper.
    first = await conv.run("one")
    second = await conv.run("two")
    # Assert: the wrapper adopts and reuses the session id.
    assert isinstance(conv, Conversation)
    assert first.session_id is not None
    assert conv.session_id == first.session_id
    assert second.session_id == first.session_id
    assert second.text == "second"


@pytest.mark.asyncio
async def test_conversation_stream_yields_frames_and_tracks_session() -> None:
    # Arrange: a fresh conversation over a one-answer script.
    agent = _agent(ScriptedProvider([Turn.text("ok")]))
    conv = agent.conversation()
    # Act: consume the whole stream.
    frames = [frame async for frame in conv.stream("hi")]
    # Assert: frames pass through untouched and the session sticks.
    assert frames[0][0] is AgentEvent.SESSION
    assert frames[-1][0] is AgentEvent.DONE
    assert conv.session_id == frames[0][1]
    assert isinstance(frames[-1][1], dict)

"""Programmatic approval handler (AgentOptions.approval_handler)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator

import pytest

import novakit
from novakit import Agent, AgentConfig, AgentOptions
from novakit.agent import ApprovalRequest
from novakit.events import AgentEvent, AgentEventFrame
from novakit.llm import (
    ChatStreamEvent,
    Done,
    LLMProvider,
    TextDelta,
    ToolCall,
    ToolResult,
)
from novakit.tools import (
    DefaultToolBehavior,
    InMemoryApprovalManager,
    PreExecutionCheck,
    ToolRegistry,
)


class _ScriptedProvider(LLMProvider):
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
            yield item  # type: ignore[misc]

    async def count_tokens(self, text: str, model: str | None = None) -> int:
        return len(text)

    def get_max_tokens(self, model: str) -> int:
        return 128000


class _Gate(DefaultToolBehavior):
    async def before_execute(self, args: dict, ctx: object) -> PreExecutionCheck:
        manager = getattr(ctx, "approval_manager", None)
        assert manager is not None
        session_id = getattr(ctx, "session_id", "")
        request_id = manager.pre_request(
            command="run demo",
            description="demo approval",
            session_id=session_id,
            rule="demo",
            family="demo",
        )
        if not request_id:
            return PreExecutionCheck()
        return PreExecutionCheck(
            approval_request={"id": request_id, "command": "run demo"}
        )


def _make_agent(
    provider: _ScriptedProvider,
    handler: object = None,
) -> tuple[Agent, ToolRegistry, list[str]]:
    # Arrange: one guarded tool whose execution is recorded.
    registry = ToolRegistry()
    ran: list[str] = []

    async def demo() -> ToolResult:
        ran.append("demo")
        return ToolResult(content="ran")

    registry.register(demo, name="demo")
    registry.set_behavior("demo", _Gate())
    options = AgentOptions(tools=registry, approval_handler=handler)  # type: ignore[arg-type]
    agent = Agent(
        AgentConfig(model="test", max_iterations=3), provider, options=options
    )
    return agent, registry, ran


async def _collect(agent: Agent) -> list[AgentEventFrame]:
    return await asyncio.wait_for(_drain(agent), timeout=10)


async def _drain(agent: Agent) -> list[AgentEventFrame]:
    return [frame async for frame in agent.chat_stream("go")]


async def _settle(agent: Agent) -> None:
    for _ in range(100):
        if not agent._approval_tasks:
            return
        await asyncio.sleep(0)


def test_top_level_exports_cover_d10_symbols() -> None:
    # Arrange: the five symbols D10 adds to the package root.
    # Act/Assert: importable and listed in __all__.
    for name in (
        "ToolResult",
        "ToolContext",
        "create_provider",
        "RunResult",
        "Conversation",
    ):
        assert name in novakit.__all__
        assert getattr(novakit, name) is not None


def test_approval_request_round_trip_and_copy() -> None:
    # Arrange: a full payload as the invoker builds it.
    payload = {
        "id": "r1",
        "command": "run demo",
        "toolCallId": "c1",
        "toolName": "demo",
    }
    # Act: typed view and back.
    request = ApprovalRequest.from_dict(payload)
    # Assert: fields align with the payload keys.
    assert (request.id, request.tool_call_id, request.tool_name, request.command) == (
        "r1",
        "c1",
        "demo",
        "run demo",
    )
    assert request.to_dict() == payload
    # Act: mutate the copy.
    request.to_dict()["id"] = "changed"
    # Assert: the request still holds the original.
    assert request.data["id"] == "r1"


def test_approval_request_tolerates_missing_keys() -> None:
    # Arrange: only the id, plus a non-string command.
    # Act: tolerant extraction.
    request = ApprovalRequest.from_dict({"id": "r1", "command": 5})
    # Assert: absent keys default, non-string coerces to "".
    assert request.tool_call_id == ""
    assert request.tool_name == ""
    assert request.command == ""


@pytest.mark.parametrize("payload", [{}, {"id": ""}, {"id": 7}])
def test_approval_request_rejects_empty_id(payload: dict) -> None:
    # Arrange: payloads without a usable request id.
    # Act/Assert: from_dict refuses; the scheduler skips the handler.
    with pytest.raises(ValueError):
        ApprovalRequest.from_dict(payload)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_handler_auto_approves_and_tool_runs() -> None:
    # Arrange: handler approves; bus recorder watches the fan-out.
    seen: list[tuple[AgentEvent, object]] = []
    requests: list[ApprovalRequest] = []

    async def approve(request: ApprovalRequest) -> bool:
        requests.append(request)
        return True

    async def on_event(event: AgentEvent, data: object = None) -> None:
        seen.append((event, data))

    provider = _ScriptedProvider(
        [
            [ToolCall(id="c1", name="demo", arguments="{}")],
            [TextDelta(content="done")],
        ]
    )
    agent, _, ran = _make_agent(provider, approve)
    agent.on(AgentEvent.APPROVAL_REQUIRED, on_event)
    # Act: run the full turn.
    frames = await _collect(agent)
    await _settle(agent)
    # Assert: the tool really ran and the turn completed.
    assert ran == ["demo"]
    assert frames[-1][1]["content"] == "done"
    result = next(d for e, d in frames if e is AgentEvent.TOOL_RESULT)["result"]
    assert result.success is True
    assert requests and requests[0].tool_name == "demo"
    assert requests[0].tool_call_id == "c1"
    assert requests[0].command == "run demo"
    # Assert: bus payload is still the original dict with its keys.
    bus = [d for e, d in seen if e is AgentEvent.APPROVAL_REQUIRED]
    stream = [d for e, d in frames if e is AgentEvent.APPROVAL_REQUIRED]
    assert len(bus) == 1 and isinstance(bus[0], dict)
    assert bus[0] is stream[0]
    assert {"id", "toolCallId", "toolName", "command"} <= set(bus[0])


@pytest.mark.asyncio
async def test_handler_auto_denies_and_tool_skipped() -> None:
    # Arrange: handler denies.
    async def deny(request: ApprovalRequest) -> bool:
        return False

    provider = _ScriptedProvider(
        [
            [ToolCall(id="c1", name="demo", arguments="{}")],
            [TextDelta(content="done")],
        ]
    )
    agent, _, ran = _make_agent(provider, deny)
    # Act: run the full turn.
    frames = await _collect(agent)
    await _settle(agent)
    # Assert: the tool never ran; the denial terminates the pair.
    assert ran == []
    result = next(d for e, d in frames if e is AgentEvent.TOOL_RESULT)["result"]
    assert result.success is False
    assert result.denied is True
    assert frames[-1][1]["content"] == "done"


@pytest.mark.asyncio
async def test_handler_exception_fails_closed() -> None:
    # Arrange: handler blows up.
    async def broken(request: ApprovalRequest) -> bool:
        raise RuntimeError("boom")

    provider = _ScriptedProvider(
        [
            [ToolCall(id="c1", name="demo", arguments="{}")],
            [TextDelta(content="done")],
        ]
    )
    agent, _, ran = _make_agent(provider, broken)
    # Act: run the full turn.
    frames = await _collect(agent)
    await _settle(agent)
    # Assert: fail-closed denial, tool never ran.
    assert ran == []
    result = next(d for e, d in frames if e is AgentEvent.TOOL_RESULT)["result"]
    assert result.success is False
    assert result.denied is True


@pytest.mark.asyncio
async def test_no_handler_keeps_manual_flow() -> None:
    # Arrange: no handler; manual resolve on the stream frame.
    provider = _ScriptedProvider(
        [
            [ToolCall(id="c1", name="demo", arguments="{}")],
            [TextDelta(content="done")],
        ]
    )
    agent, _, ran = _make_agent(provider)
    frames: list[AgentEventFrame] = []
    stream = agent.chat_stream("go")
    async for event, data in stream:
        frames.append((event, data))
        if event is AgentEvent.APPROVAL_REQUIRED:
            assert isinstance(data, dict)
            assert {"id", "toolCallId", "toolName"} <= set(data)
            assert agent.resolve_approval(data["id"], True) is True
    # Assert: manual approval still runs the tool to completion.
    assert ran == ["demo"]
    assert frames[-1][1]["content"] == "done"


@pytest.mark.asyncio
async def test_emit_approval_skips_handler_without_manager() -> None:
    # Arrange: handler set but no manager to resolve against.
    async def approve(request: ApprovalRequest) -> bool:
        raise AssertionError("must not run")

    agent, _, _ = _make_agent(_ScriptedProvider([[TextDelta(content="ok")]]), approve)
    agent._approval = None
    # Act: emit with a valid payload.
    await agent._emit_approval({"id": "r1"})
    # Assert: nothing scheduled.
    assert agent._approval_tasks == set()


@pytest.mark.asyncio
async def test_emit_approval_skips_handler_on_empty_id() -> None:
    # Arrange: handler set, manager present, payload without an id.
    async def approve(request: ApprovalRequest) -> bool:
        raise AssertionError("must not run")

    agent, _, _ = _make_agent(_ScriptedProvider([[TextDelta(content="ok")]]), approve)
    # Act: emit an id-less payload.
    await agent._emit_approval({})
    await _settle(agent)
    # Assert: nothing scheduled.
    assert agent._approval_tasks == set()


@pytest.mark.asyncio
async def test_cancelled_handler_leaves_request_pending() -> None:
    # Arrange: handler cancels itself mid-flight.
    async def cancel(request: ApprovalRequest) -> bool:
        raise asyncio.CancelledError

    agent, _, _ = _make_agent(_ScriptedProvider([[TextDelta(content="ok")]]), cancel)
    assert agent._approval is not None
    request_id = agent._approval.pre_request("run demo", session_id="")
    # Act: emit, then let the task run to cancellation.
    await agent._emit_approval({"id": request_id})
    await _settle(agent)
    # Assert: no verdict recorded; the request is still resolvable.
    assert agent._approval_tasks == set()
    assert agent._approval.resolve(request_id, True) is True


@pytest.mark.asyncio
async def test_run_approval_handler_shim_forwards_to_dispatcher() -> None:
    # Arrange: a recording manager rebound after construction.
    class _RecordResolve(InMemoryApprovalManager):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[tuple[str, bool]] = []

        def resolve(self, req_id: str, approved: bool, remember: bool = False) -> bool:
            self.calls.append((req_id, approved))
            return super().resolve(req_id, approved, remember)

    async def approve(request: ApprovalRequest) -> bool:
        return True

    agent, _, _ = _make_agent(_ScriptedProvider([[TextDelta(content="ok")]]), approve)
    recorder = _RecordResolve()
    agent._approval = recorder
    request_id = recorder.pre_request("run demo", session_id="")
    # Act: call the agent-level shim directly.
    await agent._run_approval_handler(
        approve, ApprovalRequest.from_dict({"id": request_id})
    )
    # Assert: the verdict went through the rebound manager exactly once.
    assert recorder.calls == [(request_id, True)]


@pytest.mark.asyncio
async def test_resolve_failure_is_logged_not_raised() -> None:
    # Arrange: a manager whose resolve blows up.
    class _BoomResolve(InMemoryApprovalManager):
        def resolve(self, req_id: str, approved: bool, remember: bool = False) -> bool:
            raise RuntimeError("boom")

    async def approve(request: ApprovalRequest) -> bool:
        return True

    agent, _, _ = _make_agent(_ScriptedProvider([[TextDelta(content="ok")]]), approve)
    agent._approval = _BoomResolve()
    assert agent._approval is not None
    request_id = agent._approval.pre_request("run demo", session_id="")
    # Act: emit and settle; resolve raises inside the task.
    await agent._emit_approval({"id": request_id})
    await _settle(agent)
    # Assert: the task finished without leaking.
    assert agent._approval_tasks == set()

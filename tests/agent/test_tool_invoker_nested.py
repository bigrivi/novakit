"""ToolInvoker nested calls: events visible but unpersisted."""

from __future__ import annotations

import asyncio

import pytest

from novakit.agent.tool_invoker import (
    CANCELLED_TOOL_CONTENT,
    REJECTED_TOOL_CONTENT,
    ToolInvoker,
    ToolOutcome,
)
from novakit.events import AgentEvent, AgentEventFrame
from novakit.llm import FakerLLMProvider, ToolCall, ToolResult
from novakit.session import InMemorySession
from novakit.tools import PreExecutionCheck, ToolRegistry
from novakit.tools.approval import InMemoryApprovalManager
from novakit.tools.behavior import DefaultToolBehavior


async def _make_invoker(
    registry: ToolRegistry,
    session: InMemorySession,
    approval: object | None = None,
    abort_event: asyncio.Event | None = None,
) -> tuple[ToolInvoker, list[AgentEventFrame], asyncio.Event]:
    abort = abort_event or asyncio.Event()
    emitted: list[AgentEventFrame] = []

    async def emit(event: AgentEvent, data: object = None) -> None:
        emitted.append((event, data))

    async def stop() -> dict | None:
        if abort.is_set():
            return {"reason": "stopped", "content": "Stopped by user"}
        return None

    invoker = ToolInvoker(
        registry=registry,
        session=session,
        approval=approval,  # type: ignore[arg-type]
        guardrails=None,
        llm=FakerLLMProvider(seed=1),
        model="fake",
        provider="test",
        abort_event=abort,
        emit=emit,
        emit_approval=emit,
        stop_if_aborted=stop,
    )
    return invoker, emitted, abort


def _register(
    registry: ToolRegistry, name: str, func: object, behavior: object = None
) -> None:
    registry.register(func, name)  # type: ignore[arg-type]
    if behavior is not None:
        registry.set_behavior(name, behavior)  # type: ignore[arg-type]


class _Reject(DefaultToolBehavior):
    async def before_execute(self, args: dict, ctx: object) -> PreExecutionCheck:  # type: ignore[override]
        return PreExecutionCheck(allowed=False, reject_reason="nope")


class _NeedsApproval(DefaultToolBehavior):
    async def before_execute(self, args: dict, ctx: object) -> PreExecutionCheck:  # type: ignore[override]
        return PreExecutionCheck(approval_request={"id": "req-nested"})


class _DenyApprove:
    def __init__(self, manager: InMemoryApprovalManager) -> None:
        self._manager = manager

    def pre_request(self, *args: object, **kwargs: object) -> str:
        return self._manager.pre_request(*args, **kwargs)  # type: ignore[arg-type]

    def resolve(self, *args: object, **kwargs: object) -> bool:
        return self._manager.resolve(*args, **kwargs)  # type: ignore[arg-type]

    async def wait_with_heartbeat(
        self,
        req_id: str,
        heartbeat_interval: int = 15,
        abort_event: asyncio.Event | None = None,
    ):
        yield False


class _HeartbeatApprove:
    async def wait_with_heartbeat(
        self,
        req_id: str,
        heartbeat_interval: int = 15,
        abort_event: asyncio.Event | None = None,
    ):
        yield None
        yield True


@pytest.mark.asyncio
async def test_nested_success_emits_but_does_not_persist() -> None:
    session = InMemorySession()
    await session.create_session()
    registry = ToolRegistry()
    called = False

    async def inner() -> ToolResult:
        nonlocal called
        called = True
        return ToolResult(content="inner-ok")

    _register(registry, "inner", inner)
    invoker, emitted, _ = await _make_invoker(registry, session)
    before = len(await session.get_messages())

    result = await invoker.invoke_nested(
        "parent-1", ToolCall(id="n1", name="inner", arguments="{}"), {}
    )

    assert called is True
    assert result.success is True
    assert result.content == "inner-ok"
    kinds = [e for e, _ in emitted]
    assert kinds.count(AgentEvent.TOOL_CALL) == 1
    assert kinds.count(AgentEvent.TOOL_RESULT) == 1
    assert len(await session.get_messages()) == before


@pytest.mark.asyncio
async def test_nested_behavior_rejection_denied_without_persist() -> None:
    session = InMemorySession()
    await session.create_session()
    registry = ToolRegistry()
    ran = False

    async def never() -> ToolResult:
        nonlocal ran
        ran = True
        return ToolResult(content="ran")

    _register(registry, "blocked", never, _Reject())
    invoker, emitted, _ = await _make_invoker(registry, session)
    before = len(await session.get_messages())

    result = await invoker.invoke_nested(
        "parent-1", ToolCall(id="n1", name="blocked", arguments="{}"), {}
    )

    assert ran is False
    assert result.denied is True
    assert result.success is False
    assert kinds_contain_terminal(emitted)
    assert len(await session.get_messages()) == before


def kinds_contain_terminal(emitted: list[AgentEventFrame]) -> bool:
    kinds = [e for e, _ in emitted]
    return AgentEvent.TOOL_CALL in kinds and AgentEvent.TOOL_RESULT in kinds


@pytest.mark.asyncio
async def test_nested_approval_rejection_keeps_order_without_persist() -> None:
    session = InMemorySession()
    await session.create_session()
    registry = ToolRegistry()
    ran = False

    async def never() -> ToolResult:
        nonlocal ran
        ran = True
        return ToolResult(content="ran")

    _register(registry, "gated", never, _NeedsApproval())
    manager = InMemoryApprovalManager()
    invoker, emitted, _ = await _make_invoker(
        registry, session, approval=_DenyApprove(manager)
    )
    before = len(await session.get_messages())

    result = await invoker.invoke_nested(
        "parent-1", ToolCall(id="n1", name="gated", arguments="{}"), {}
    )

    assert ran is False
    assert result.denied is True
    kinds = [e for e, _ in emitted]
    assert kinds == [
        AgentEvent.TOOL_CALL,
        AgentEvent.APPROVAL_REQUIRED,
        AgentEvent.APPROVAL_RESULT,
        AgentEvent.TOOL_RESULT,
    ]
    assert REJECTED_TOOL_CONTENT in result.content
    assert len(await session.get_messages()) == before


@pytest.mark.asyncio
async def test_nested_end_to_end_outer_tool_calls_inner() -> None:
    session = InMemorySession()
    await session.create_session()
    registry = ToolRegistry()

    async def inner(x: int = 0) -> ToolResult:
        return ToolResult(content=f"inner:{x}")

    async def outer(turn_context=None) -> ToolResult:
        assert turn_context is not None
        assert turn_context.invoke_nested is not None
        nested = await turn_context.invoke_nested(
            "outer-call-1",
            ToolCall(id="n1", name="inner", arguments="{}"),
            {"x": 41},
        )
        return ToolResult(content=f"outer saw {nested.content}")

    _register(registry, "inner", inner)
    _register(registry, "outer", outer)
    invoker, _, _ = await _make_invoker(registry, session)
    before = len(await session.get_messages())

    frames = [
        f
        async for f in invoker.run(
            [ToolCall(id="outer-call-1", name="outer", arguments="{}")]
        )
    ]

    assert frames[-1][1]["result"].content == "outer saw inner:41"
    stored = await session.get_messages()
    # Only the outer tool message is persisted, never the nested one.
    assert len(stored) == before + 1
    assert stored[-1].tool_call_id == "outer-call-1"


@pytest.mark.asyncio
async def test_nested_cancelled_has_terminal_state_without_persist() -> None:
    session = InMemorySession()
    await session.create_session()
    registry = ToolRegistry()

    async def slow() -> ToolResult:
        raise AssertionError("must not run")

    _register(registry, "slow", slow)
    invoker, emitted, abort = await _make_invoker(registry, session)
    orig_stop = invoker._stop_if_aborted
    calls = 0

    async def flipping() -> dict | None:
        nonlocal calls
        calls += 1
        if calls >= 2:
            abort.set()
        return await orig_stop()

    invoker._stop_if_aborted = flipping  # type: ignore[method-assign]
    before = len(await session.get_messages())

    result = await invoker.invoke_nested(
        "parent-1", ToolCall(id="n1", name="slow", arguments="{}"), {}
    )

    assert result.success is False
    assert result.content == CANCELLED_TOOL_CONTENT
    # The child DONE is mapped, never forwarded: no DONE on the parent stream.
    assert [e for e, _ in emitted] == [
        AgentEvent.TOOL_CALL,
        AgentEvent.TOOL_RESULT,
    ]
    assert len(await session.get_messages()) == before


@pytest.mark.asyncio
async def test_nested_inflight_cancel_emits_terminal_and_reraises() -> None:
    session = InMemorySession()
    await session.create_session()
    registry = ToolRegistry()
    started = asyncio.Event()
    finished = asyncio.Event()

    async def slow() -> ToolResult:
        started.set()
        try:
            await asyncio.sleep(30)
        finally:
            finished.set()
        return ToolResult(content="slow")

    _register(registry, "slow", slow)
    invoker, emitted, _ = await _make_invoker(registry, session)
    before = len(await session.get_messages())

    task = asyncio.create_task(
        invoker.invoke_nested(
            "parent-1", ToolCall(id="n1", name="slow", arguments="{}"), {}
        )
    )
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # The try/finally in execute_with_abort recycles tool/abort watchers
    # before the cancellation propagates: cleanup is already done here.
    assert finished.is_set()
    assert [e for e, _ in emitted] == [
        AgentEvent.TOOL_CALL,
        AgentEvent.TOOL_RESULT,
    ]
    results = [d for e, d in emitted if e is AgentEvent.TOOL_RESULT]
    assert results[0]["result"].content == CANCELLED_TOOL_CONTENT
    assert len(await session.get_messages()) == before


@pytest.mark.asyncio
async def test_nested_cancel_before_announce_emits_nothing() -> None:
    session = InMemorySession()
    await session.create_session()
    registry = ToolRegistry()

    async def slow() -> ToolResult:
        raise AssertionError("must not run")

    _register(registry, "slow", slow)
    invoker, emitted, _ = await _make_invoker(registry, session)
    before = len(await session.get_messages())

    # Cancelled synchronously before its first step: the coroutine never
    # enters the child loop, so no orphan result may appear.
    task = asyncio.create_task(
        invoker.invoke_nested(
            "parent-1", ToolCall(id="n1", name="slow", arguments="{}"), {}
        )
    )
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert emitted == []
    assert len(await session.get_messages()) == before


@pytest.mark.asyncio
async def test_nested_requires_input_maps_without_forwarding_done() -> None:
    session = InMemorySession()
    await session.create_session()
    registry = ToolRegistry()

    async def need() -> ToolResult:
        return ToolResult(content="ask", requires_input=True)

    _register(registry, "need", need)
    invoker, emitted, _ = await _make_invoker(registry, session)
    before = len(await session.get_messages())

    result = await invoker.invoke_nested(
        "parent-1", ToolCall(id="n1", name="need", arguments="{}"), {}
    )

    # Success preserved so the outer run pauses instead of skipping.
    assert result.success is True
    assert result.requires_input is True
    assert result.content == "ask"
    assert [e for e, _ in emitted] == [
        AgentEvent.TOOL_CALL,
        AgentEvent.TOOL_RESULT,
    ]
    assert len(await session.get_messages()) == before


@pytest.mark.asyncio
async def test_nested_requires_input_pauses_outer_turn() -> None:
    session = InMemorySession()
    await session.create_session()
    registry = ToolRegistry()

    async def need() -> ToolResult:
        return ToolResult(content="ask", requires_input=True)

    async def outer(turn_context=None) -> ToolResult:
        assert turn_context is not None
        return await turn_context.invoke_nested(
            "outer-call-1",
            ToolCall(id="n1", name="need", arguments="{}"),
            {},
        )

    _register(registry, "need", need)
    _register(registry, "outer", outer)
    invoker, _, _ = await _make_invoker(registry, session)
    before = len(await session.get_messages())

    frames = [
        f
        async for f in invoker.run(
            [ToolCall(id="outer-call-1", name="outer", arguments="{}")]
        )
    ]

    assert invoker.outcome is ToolOutcome.NEEDS_INPUT
    # Exactly one DONE: the outer turn's own. The child DONE never forwards.
    dones = [d for e, d in frames if e is AgentEvent.DONE]
    assert len(dones) == 1
    assert dones[0]["reason"] == "requires_input"
    outer_results = [
        d
        for e, d in frames
        if e is AgentEvent.TOOL_RESULT and d["tool_call_id"] == "outer-call-1"
    ]
    assert len(outer_results) == 1
    assert outer_results[0]["result"].requires_input is True
    stored = await session.get_messages()
    assert len(stored) == before + 1
    assert stored[-1].tool_call_id == "outer-call-1"


@pytest.mark.asyncio
async def test_nested_rejects_empty_ids() -> None:
    session = InMemorySession()
    await session.create_session()
    registry = ToolRegistry()
    invoker, _, _ = await _make_invoker(registry, session)

    with pytest.raises(ValueError):
        await invoker.invoke_nested("", ToolCall(id="n1", name="x", arguments="{}"), {})
    with pytest.raises(ValueError):
        await invoker.invoke_nested(
            "parent-1", ToolCall(id="", name="x", arguments="{}"), {}
        )


def _frame_key(event: AgentEvent, data: object) -> tuple[AgentEvent, str]:
    if event is AgentEvent.TOOL_CALL:
        return (event, data.id)  # type: ignore[union-attr]
    if event is AgentEvent.TOOL_RESULT:
        assert isinstance(data, dict)
        return (event, data["tool_call_id"])
    return (event, "")


@pytest.mark.asyncio
async def test_outer_run_yields_nested_frames_in_order() -> None:
    session = InMemorySession()
    await session.create_session()
    registry = ToolRegistry()

    async def inner() -> ToolResult:
        return ToolResult(content="inner-ok")

    async def outer(turn_context=None) -> ToolResult:
        nested = await turn_context.invoke_nested(
            "outer-call-1",
            ToolCall(id="n1", name="inner", arguments="{}"),
            {},
        )
        return ToolResult(content=f"outer saw {nested.content}")

    _register(registry, "inner", inner)
    _register(registry, "outer", outer)
    invoker, _, _ = await _make_invoker(registry, session)

    frames = [
        f
        async for f in invoker.run(
            [ToolCall(id="outer-call-1", name="outer", arguments="{}")]
        )
    ]

    assert [_frame_key(e, d) for e, d in frames] == [
        (AgentEvent.TOOL_CALL, "outer-call-1"),
        (AgentEvent.TOOL_CALL, "n1"),
        (AgentEvent.TOOL_RESULT, "n1"),
        (AgentEvent.TOOL_RESULT, "outer-call-1"),
    ]
    assert frames[-1][1]["result"].content == "outer saw inner-ok"


@pytest.mark.asyncio
async def test_outer_run_nested_bus_emit_exactly_once() -> None:
    session = InMemorySession()
    await session.create_session()
    registry = ToolRegistry()

    async def inner() -> ToolResult:
        return ToolResult(content="inner-ok")

    async def outer(turn_context=None) -> ToolResult:
        nested = await turn_context.invoke_nested(
            "outer-call-1",
            ToolCall(id="n1", name="inner", arguments="{}"),
            {},
        )
        return ToolResult(content=f"outer saw {nested.content}")

    _register(registry, "inner", inner)
    _register(registry, "outer", outer)
    invoker, emitted, _ = await _make_invoker(registry, session)

    frames = [
        f
        async for f in invoker.run(
            [ToolCall(id="outer-call-1", name="outer", arguments="{}")]
        )
    ]

    # Yielding never re-emits: the bus carries the same frames exactly once.
    assert [e for e, _ in emitted] == [e for e, _ in frames]
    assert [_frame_key(e, d) for e, d in emitted].count(
        (AgentEvent.TOOL_CALL, "n1")
    ) == 1
    assert [_frame_key(e, d) for e, d in emitted].count(
        (AgentEvent.TOOL_RESULT, "n1")
    ) == 1


@pytest.mark.asyncio
async def test_outer_run_yields_nested_approval_live() -> None:
    session = InMemorySession()
    await session.create_session()
    registry = ToolRegistry()

    async def gated() -> ToolResult:
        return ToolResult(content="gated-ok")

    async def outer(turn_context=None) -> ToolResult:
        nested = await turn_context.invoke_nested(
            "outer-call-1",
            ToolCall(id="n1", name="gated", arguments="{}"),
            {},
        )
        return ToolResult(content=f"outer saw {nested.content}")

    _register(registry, "gated", gated, _NeedsApproval())
    _register(registry, "outer", outer)
    invoker, emitted, _ = await _make_invoker(
        registry, session, approval=_HeartbeatApprove()
    )

    frames = [
        f
        async for f in invoker.run(
            [ToolCall(id="outer-call-1", name="outer", arguments="{}")]
        )
    ]

    assert [e for e, _ in frames] == [
        AgentEvent.TOOL_CALL,
        AgentEvent.TOOL_CALL,
        AgentEvent.APPROVAL_REQUIRED,
        AgentEvent.APPROVAL_HEARTBEAT,
        AgentEvent.TOOL_RESULT,
        AgentEvent.TOOL_RESULT,
    ]
    assert frames[-1][1]["result"].content == "outer saw gated-ok"
    assert [e for e, _ in emitted].count(AgentEvent.APPROVAL_REQUIRED) == 1
    assert [e for e, _ in emitted].count(AgentEvent.APPROVAL_HEARTBEAT) == 1


@pytest.mark.asyncio
async def test_outer_run_cancel_cleans_tasks_and_queue() -> None:
    session = InMemorySession()
    await session.create_session()
    registry = ToolRegistry()
    started = asyncio.Event()
    finished = asyncio.Event()

    async def slow() -> ToolResult:
        started.set()
        try:
            await asyncio.sleep(30)
        finally:
            finished.set()
        return ToolResult(content="slow")

    async def outer(turn_context=None) -> ToolResult:
        return await turn_context.invoke_nested(
            "outer-call-1",
            ToolCall(id="n1", name="slow", arguments="{}"),
            {},
        )

    _register(registry, "slow", slow)
    _register(registry, "outer", outer)
    invoker, _emitted, _ = await _make_invoker(registry, session)

    async def collect() -> list[AgentEventFrame]:
        return [
            f
            async for f in invoker.run(
                [ToolCall(id="outer-call-1", name="outer", arguments="{}")]
            )
        ]

    task = asyncio.create_task(collect())
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert finished.is_set()
    assert invoker._draining_nested is False
    assert invoker._nested_queue.empty()
    leaked = [
        t
        for t in asyncio.all_tasks()
        if t.get_name()
        in {
            "tool_exec_outer-call-1",
            "nested_drain",
            "tool_outer",
            "tool_slow",
            "abort_watcher",
        }
        and not t.done()
    ]
    assert leaked == []


@pytest.mark.asyncio
async def test_run_aclose_during_nested_cleans_up() -> None:
    session = InMemorySession()
    await session.create_session()
    registry = ToolRegistry()
    started = asyncio.Event()
    finished = asyncio.Event()

    async def slow() -> ToolResult:
        started.set()
        try:
            await asyncio.sleep(30)
        finally:
            finished.set()
        return ToolResult(content="slow")

    async def outer(turn_context=None) -> ToolResult:
        return await turn_context.invoke_nested(
            "outer-call-1",
            ToolCall(id="n1", name="slow", arguments="{}"),
            {},
        )

    _register(registry, "slow", slow)
    _register(registry, "outer", outer)
    invoker, emitted, _ = await _make_invoker(registry, session)

    agen = invoker.run([ToolCall(id="outer-call-1", name="outer", arguments="{}")])
    first = await anext(agen)
    assert first[0] is AgentEvent.TOOL_CALL
    second = await anext(agen)
    assert _frame_key(*second) == (AgentEvent.TOOL_CALL, "n1")
    await started.wait()
    # Closing a suspended generator must not raise RuntimeError, and the
    # GeneratorExit path cancels without awaiting.
    await agen.aclose()

    names = {
        "tool_exec_outer-call-1",
        "nested_drain",
        "tool_outer",
        "tool_slow",
        "abort_watcher",
    }
    for _ in range(500):
        pending = [
            t for t in asyncio.all_tasks() if t.get_name() in names and not t.done()
        ]
        if not pending:
            break
        await asyncio.sleep(0.01)
    assert finished.is_set()
    assert invoker._draining_nested is False
    assert invoker._nested_queue.empty()
    assert pending == []
    # The announced nested call still got its single terminal frame on the bus.
    assert [_frame_key(e, d) for e, d in emitted] == [
        (AgentEvent.TOOL_CALL, "outer-call-1"),
        (AgentEvent.TOOL_CALL, "n1"),
        (AgentEvent.TOOL_RESULT, "n1"),
    ]

"""B3: ToolInvoker.execute contract — sync/async/returns/errors/cancel."""

from __future__ import annotations

import asyncio

import pytest

from novakit.agent.tool_invoker import ToolInvoker
from novakit.events import AgentEvent
from novakit.llm import FakerLLMProvider, ToolCall, ToolResult
from novakit.session import InMemorySession
from novakit.tools import ToolRegistry


async def _make_invoker(registry: ToolRegistry) -> ToolInvoker:
    session = InMemorySession()
    await session.create_session()

    async def emit(event: AgentEvent, data: object = None) -> None:
        return None

    async def stop() -> dict | None:
        return None

    return ToolInvoker(
        registry=registry,
        session=session,
        approval=None,
        guardrails=None,
        llm=FakerLLMProvider(seed=1),
        model="fake",
        provider="test",
        abort_event=asyncio.Event(),
        emit=emit,
        emit_approval=emit,
        stop_if_aborted=stop,
    )


def _call(name: str) -> ToolCall:
    return ToolCall(id="call-1", name=name, arguments="{}")


@pytest.mark.asyncio
async def test_execute_sync_function() -> None:
    registry = ToolRegistry()
    registry.register_direct(
        name="sync-tool", description="s", func=lambda: "sync-ok", params_schema={}
    )
    invoker = await _make_invoker(registry)
    result = await invoker.execute(_call("sync-tool"), {})
    assert isinstance(result, ToolResult)
    assert result.success is True
    assert result.content == "sync-ok"


@pytest.mark.asyncio
async def test_execute_async_returns_str() -> None:
    registry = ToolRegistry()

    async def str_tool() -> str:  # type: ignore[return]
        return "hello"

    registry.register(str_tool, "str-tool")
    invoker = await _make_invoker(registry)
    result = await invoker.execute(_call("str-tool"), {})
    assert isinstance(result, ToolResult)
    assert result.content == "hello"


@pytest.mark.asyncio
async def test_execute_returns_dict_list_none_other() -> None:
    registry = ToolRegistry()

    async def dict_tool() -> dict:  # type: ignore[return]
        return {"a": 1}

    async def list_tool() -> list:  # type: ignore[return]
        return [1, 2]

    async def none_tool() -> None:  # type: ignore[return]
        return None

    async def int_tool() -> int:  # type: ignore[return]
        return 42

    registry.register(dict_tool, "dict-tool")
    registry.register(list_tool, "list-tool")
    registry.register(none_tool, "none-tool")
    registry.register(int_tool, "int-tool")
    invoker = await _make_invoker(registry)

    result = await invoker.execute(_call("dict-tool"), {})
    assert result.content == '{"a": 1}'
    result = await invoker.execute(_call("list-tool"), {})
    assert result.content == "[1, 2]"
    result = await invoker.execute(_call("none-tool"), {})
    assert isinstance(result, ToolResult) and result.content == ""
    result = await invoker.execute(_call("int-tool"), {})
    assert result.content == "42"


@pytest.mark.asyncio
async def test_execute_exception_fills_error() -> None:
    registry = ToolRegistry()

    async def boom() -> ToolResult:
        raise RuntimeError("kaput")

    registry.register(boom, "boom")
    invoker = await _make_invoker(registry)
    result = await invoker.execute(_call("boom"), {})
    assert result.success is False
    assert result.content == "Tool error: kaput"
    assert result.error == "kaput"


@pytest.mark.asyncio
async def test_execute_sync_exception_fills_error() -> None:
    registry = ToolRegistry()

    def sync_boom() -> ToolResult:
        raise ValueError("sync-kaput")

    registry.register_direct(
        name="sync-boom", description="s", func=sync_boom, params_schema={}
    )
    invoker = await _make_invoker(registry)
    result = await invoker.execute(_call("sync-boom"), {})
    assert result.success is False
    assert result.content.startswith("Tool error: ")
    assert result.error == "sync-kaput"


@pytest.mark.asyncio
async def test_execute_cancelled_propagates() -> None:
    registry = ToolRegistry()

    async def slow() -> ToolResult:
        await asyncio.sleep(30)
        return ToolResult(content="x")

    registry.register(slow, "slow")
    invoker = await _make_invoker(registry)
    task = asyncio.create_task(invoker.execute(_call("slow"), {}))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

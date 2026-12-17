"""ToolContext.tool_call_id carries the outer call id into tools."""

from __future__ import annotations

import asyncio

import pytest

from novakit.agent.tool_invoker import ToolInvoker
from novakit.events import AgentEvent
from novakit.llm import FakerLLMProvider, ToolCall, ToolResult
from novakit.session import InMemorySession
from novakit.tools import ToolRegistry


async def _make_invoker(
    registry: ToolRegistry, session: InMemorySession
) -> ToolInvoker:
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


@pytest.mark.asyncio
async def test_tool_reads_own_tool_call_id() -> None:
    session = InMemorySession()
    await session.create_session()
    registry = ToolRegistry()
    seen: dict[str, str] = {}

    async def probe(turn_context=None) -> ToolResult:
        seen["id"] = turn_context.tool_call_id
        return ToolResult(content="ok")

    registry.register(probe, name="probe")
    invoker = await _make_invoker(registry, session)

    [f async for f in invoker.run([ToolCall(id="c1", name="probe", arguments="{}")])]

    assert seen["id"] == "c1"


@pytest.mark.asyncio
async def test_nested_tool_reads_nested_call_id() -> None:
    session = InMemorySession()
    await session.create_session()
    registry = ToolRegistry()
    seen: dict[str, str] = {}

    async def inner(turn_context=None) -> ToolResult:
        seen["inner"] = turn_context.tool_call_id
        return ToolResult(content="inner-ok")

    async def outer(turn_context=None) -> ToolResult:
        seen["outer"] = turn_context.tool_call_id
        assert turn_context.invoke_nested is not None
        await turn_context.invoke_nested(
            turn_context.tool_call_id,
            ToolCall(id="n1", name="inner", arguments="{}"),
            {},
        )
        return ToolResult(content="ok")

    registry.register(inner, name="inner")
    registry.register(outer, name="outer")
    invoker = await _make_invoker(registry, session)

    [f async for f in invoker.run([ToolCall(id="c1", name="outer", arguments="{}")])]

    assert seen["outer"] == "c1"
    assert seen["inner"] == "n1"


@pytest.mark.asyncio
async def test_empty_id_stays_empty() -> None:
    session = InMemorySession()
    await session.create_session()
    registry = ToolRegistry()

    async def probe(turn_context=None) -> ToolResult:
        return ToolResult(content="ok")

    registry.register(probe, name="probe")
    invoker = await _make_invoker(registry, session)
    tool = registry.get("probe")
    assert tool is not None

    arguments: dict = {}
    invoker._executor.inject_implicit_arguments(tool, arguments)

    assert arguments["turn_context"].tool_call_id == ""


def test_positional_fourth_arg_still_binds_tool_schemas() -> None:
    # Regression: tool_call_id sits after invoke_nested, so legacy
    # positional construction keeps binding the 4th arg to tool_schemas.
    from novakit.tools.context import ToolContext

    llm = FakerLLMProvider(seed=1)
    schemas = [{"type": "function"}]
    ctx = ToolContext(llm, "m", "p", schemas)  # type: ignore[arg-type]
    assert ctx.tool_schemas == schemas
    assert ctx.tool_call_id == ""

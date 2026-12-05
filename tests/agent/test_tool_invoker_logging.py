"""Tool-invoker logging must not leak payloads at INFO level."""

from __future__ import annotations

import asyncio
import logging

import pytest

from novakit.agent.tool_invoker import ToolInvoker
from novakit.events import AgentEvent
from novakit.llm import FakerLLMProvider, ToolCall, ToolResult
from novakit.session import InMemorySession
from novakit.tools import ToolRegistry

SECRET = "SECRET-TOKEN-abc123"
SECRET_RESULT = "result-SECRET-TOKEN-abc123"


def _make_invoker(
    registry: ToolRegistry, session: InMemorySession
) -> tuple[ToolInvoker, list]:
    emitted: list = []

    async def emit(event: AgentEvent, data: object = None) -> None:
        emitted.append((event, data))

    async def stop_if_aborted() -> dict | None:
        return None

    invoker = ToolInvoker(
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
        stop_if_aborted=stop_if_aborted,
    )
    return invoker, emitted


@pytest.mark.asyncio
async def test_tool_arguments_and_result_preview_not_logged_at_info(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = InMemorySession()
    await session.create_session()
    registry = ToolRegistry()

    async def echo_secret(api_key: str) -> ToolResult:
        return ToolResult(content=f"result-{api_key}")

    registry.register(echo_secret, name="echo_secret")
    invoker, _ = _make_invoker(registry, session)

    caplog.set_level(logging.DEBUG, logger="novakit.agent.tool_invoker")
    result = await invoker.execute(
        ToolCall(
            id="call-1",
            name="echo_secret",
            arguments='{"api_key": "SECRET-TOKEN-abc123"}',
        ),
        {"api_key": SECRET},
    )

    assert result.success is True
    info_messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.INFO
    ]
    assert info_messages, "expected at least one INFO line for the tool run"
    assert all(SECRET not in message for message in info_messages)
    assert all(SECRET_RESULT not in message for message in info_messages)
    assert any("echo_secret" in message for message in info_messages)

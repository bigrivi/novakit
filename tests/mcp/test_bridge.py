"""Direct tests for the MCP-to-registry bridge."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from novakit.mcp import register_mcp_tools
from novakit.mcp.client import ToolCallResult
from novakit.mcp.transport import McpError
from novakit.tools import ToolRegistry


def _client(
    tools: list[dict[str, Any]],
    result: ToolCallResult | None = None,
    error: Exception | None = None,
) -> SimpleNamespace:
    namespace = SimpleNamespace()
    namespace.list_tools = AsyncMock(return_value=tools)
    if error is not None:
        namespace.call_tool_result = AsyncMock(side_effect=error)
    else:
        namespace.call_tool_result = AsyncMock(return_value=result)
    return namespace


def _ok(text: str = "hi") -> ToolCallResult:
    return ToolCallResult(
        content=[{"type": "text", "text": text}],
        is_error=False,
        text=text,
    )


def _tools() -> list[dict[str, Any]]:
    return [
        {
            "name": "echo",
            "description": "Echo text back",
            "inputSchema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
            },
        },
        {"name": "list_services.v2", "description": "Dotted name"},
    ]


@pytest.mark.asyncio
async def test_bridge_registers_prefixed_names_with_metadata() -> None:
    registry = ToolRegistry()
    client = _client(_tools(), _ok("hi"))
    names = await register_mcp_tools(registry, client, server_name="demo")
    assert names == ["mcp__demo__echo", "mcp__demo__list_services_v2"]
    echo = registry.get("mcp__demo__echo")
    assert echo is not None
    assert echo.from_mcp is True
    assert echo.read_only is False
    assert echo.description == "Echo text back"
    assert echo.params_schema == {
        "type": "object",
        "properties": {"text": {"type": "string"}},
    }
    dotted = registry.get("mcp__demo__list_services_v2")
    assert dotted is not None
    assert dotted.params_schema == {"type": "object", "properties": {}}
    result = await echo.func(text="hi")
    assert result.success is True
    assert result.content == "hi"
    client.call_tool_result.assert_awaited_once_with("echo", {"text": "hi"})


@pytest.mark.asyncio
async def test_bridge_never_takes_existing_registry_names() -> None:
    registry = ToolRegistry()

    async def _host() -> str:
        return "host"

    registry.register_direct("mcp__demo__echo", "host tool", _host, {})
    client = _client(_tools(), _ok("hi"))
    names = await register_mcp_tools(registry, client, server_name="demo")
    assert len(names) == 2
    assert "mcp__demo__echo" not in names
    assert registry.get("mcp__demo__echo") is not None
    assert registry.get("mcp__demo__echo").func is _host


@pytest.mark.asyncio
async def test_bridge_prefix_false_uses_bare_names() -> None:
    registry = ToolRegistry()
    client = _client(_tools(), _ok("hi"))
    names = await register_mcp_tools(registry, client, server_name="demo", prefix=False)
    assert names == ["echo", "list_services_v2"]


@pytest.mark.asyncio
async def test_bridge_prefix_false_still_avoids_reserved_names() -> None:
    registry = ToolRegistry()

    async def _host() -> str:
        return "host"

    registry.register_direct("echo", "host tool", _host, {})
    client = _client(_tools(), _ok("hi"))
    names = await register_mcp_tools(registry, client, server_name="demo", prefix=False)
    assert "echo" not in names
    assert len(set(names)) == 2


@pytest.mark.asyncio
async def test_bridge_is_error_maps_to_failed_result() -> None:
    registry = ToolRegistry()
    client = _client(
        _tools(),
        ToolCallResult(
            content=[{"type": "text", "text": "boom"}],
            is_error=True,
            text="boom",
        ),
    )
    await register_mcp_tools(registry, client, server_name="demo")
    echo = registry.get("mcp__demo__echo")
    assert echo is not None
    result = await echo.func(text="hi")
    assert result.success is False
    assert result.content == "boom"
    assert result.error == "boom"


@pytest.mark.asyncio
async def test_bridge_mcp_error_maps_to_failed_result() -> None:
    registry = ToolRegistry()
    client = _client(_tools(), error=McpError(-32602, "unknown tool"))
    await register_mcp_tools(registry, client, server_name="demo")
    echo = registry.get("mcp__demo__echo")
    assert echo is not None
    result = await echo.func(text="hi")
    assert result.success is False
    assert result.content == "MCP error: unknown tool"
    assert result.error == "MCP error: unknown tool"


@pytest.mark.asyncio
async def test_bridge_empty_tool_list_registers_nothing() -> None:
    registry = ToolRegistry()
    client = _client([])
    assert await register_mcp_tools(registry, client, server_name="demo") == []
    assert registry.tools == {}

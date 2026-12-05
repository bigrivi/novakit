"""Bridge MCP server tools into a host :class:`ToolRegistry`."""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import Any

from novakit.llm.provider import ToolResult
from novakit.mcp.client import McpClient
from novakit.mcp.naming import allocate
from novakit.mcp.transport import McpError
from novakit.tools.registry import ToolRegistry


async def register_mcp_tools(
    registry: ToolRegistry,
    client: McpClient,
    *,
    server_name: str,
    prefix: bool = True,
) -> list[str]:
    """Register every tool from *client* into *registry*.

    Args:
        registry: Host registry receiving the tools.
        client: Connected client whose ``list_tools`` supplies the tools.
        server_name: Configured server name used for name allocation.
        prefix: Whether to namespace tools as ``mcp__<server>__<tool>``.
            Off keeps each tool's own sanitized name; collisions are still
            resolved by hashing.

    Returns:
        The public names registered, in deterministic ``(server, tool)`` order.

    A server's side effects are unknown, so every bridged tool registers
    with ``read_only=False`` even when its description sounds harmless.
    """
    tools = await client.list_tools()
    if not tools:
        return []
    names = allocate(
        [(server_name, item["name"]) for item in tools],
        reserved=set(registry.tools),
        unprefixed=[] if prefix else [server_name],
    )
    by_name = {item["name"]: item for item in tools}
    registered: list[str] = []
    for (_server, remote), public in sorted(names.items()):

        def _bind(remote_name: str) -> Callable[..., Coroutine[Any, Any, ToolResult]]:
            async def _call(**kwargs: Any) -> ToolResult:
                try:
                    result = await client.call_tool_result(remote_name, kwargs)
                except McpError as exc:
                    text = f"MCP error: {exc.message}"
                    return ToolResult(success=False, content=text, error=text)
                if result.is_error:
                    return ToolResult(
                        success=False, content=result.text, error=result.text
                    )
                return ToolResult(content=result.text)

            return _call

        meta = by_name[remote]
        registry.register_direct(
            public,
            meta.get("description") or "",
            _bind(remote),
            meta.get("inputSchema") or {"type": "object", "properties": {}},
            from_mcp=True,
            read_only=False,
        )
        registered.append(public)
    return registered

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from novakit.mcp.transport import McpTransport
from novakit.version import __version__

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolCallResult:
    """Structured outcome of a ``tools/call`` request.

    Attributes:
        content: Raw content blocks as returned by the server.
        is_error: Value of the server's ``isError`` flag (default ``False``).
        text: ``content`` flattened to plain text, same as :meth:`McpClient.call_tool`
            returns.
    """

    content: list[dict[str, Any]]
    is_error: bool
    text: str


class McpClient:
    """Small MCP JSON-RPC client with injectable product identity."""

    def __init__(
        self,
        name: str,
        transport: McpTransport,
        *,
        client_name: str = "novakit",
        client_version: str | None = None,
    ) -> None:
        self.name = name
        self._transport = transport
        self._client_info = {
            "name": client_name,
            "version": client_version or __version__,
        }
        self._capabilities: dict[str, Any] = {}
        self._server_info: dict[str, Any] = {}
        self._tools: list[dict[str, Any]] = []
        self._initialized = False

    async def initialize(self) -> dict[str, Any]:
        result = await self._transport.send_request(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": dict(self._client_info),
            },
        )
        self._capabilities = result.get("capabilities", {})
        self._server_info = result.get("serverInfo", {})
        await self._transport.send_notification("notifications/initialized")
        self._initialized = True
        log.info(
            "MCP client '%s' connected — server=%s",
            self.name,
            self._server_info.get("name", "unknown"),
        )
        return result

    async def list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            params = {"cursor": cursor} if cursor is not None else None
            result = await self._transport.send_request("tools/list", params)
            tools.extend(result.get("tools", []))
            cursor = result.get("nextCursor")
            if not cursor:
                break
        self._tools = tools
        return self._tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """Call a tool and return its content flattened to plain text.

        Note: a tool-reported failure (``isError: true``) is intentionally
        not raised here; the text is returned as-is. Use
        :meth:`call_tool_result` to inspect ``is_error``.
        """
        return (await self.call_tool_result(name, arguments)).text

    async def call_tool_result(
        self, name: str, arguments: dict[str, Any]
    ) -> ToolCallResult:
        """Call a tool and return the structured result including ``is_error``.

        Args:
            name: Tool name as reported by ``list_tools``.
            arguments: Tool arguments.

        Returns:
            The content blocks, the server's ``isError`` flag, and the
            flattened text.
        """
        result = await self._transport.send_request(
            "tools/call",
            {
                "name": name,
                "arguments": arguments,
            },
        )
        content = result.get("content", [])
        return ToolCallResult(
            content=content,
            is_error=bool(result.get("isError", False)),
            text=self._format_content(content),
        )

    def _format_content(self, content: list[dict]) -> str:
        parts = []
        for item in content:
            item_type = item.get("type", "text")
            if item_type == "text":
                parts.append(item.get("text", ""))
            elif item_type == "resource":
                resource = item.get("resource", {})
                blob = resource.get("blob") or resource.get("text", "")
                mime = resource.get("mimeType", "")
                if mime.startswith("image/"):
                    parts.append(f"[Image: {resource.get('uri', 'unknown')}]")
                else:
                    parts.append(blob)
            elif item_type == "image":
                parts.append(f"[Image: {item.get('mimeType', 'unknown')} data]")
            else:
                parts.append(str(item))
        return "\n".join(parts)

    async def close(self) -> None:
        await self._transport.close()
        self._initialized = False

    @property
    def is_initialized(self) -> bool:
        return self._initialized

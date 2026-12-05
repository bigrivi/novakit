"""Optional portable MCP client, transports, and tool naming."""

from novakit.mcp.bridge import register_mcp_tools
from novakit.mcp.client import McpClient, ToolCallResult
from novakit.mcp.naming import (
    MAX_TOOL_NAME_LENGTH,
    MCP_TOOL_PREFIX,
    McpNamingError,
    allocate,
    qualify,
    sanitize,
)
from novakit.mcp.transport import (
    HttpTransport,
    McpError,
    McpTransport,
    StdioTransport,
    create_transport,
)

__all__ = [
    "MAX_TOOL_NAME_LENGTH",
    "MCP_TOOL_PREFIX",
    "HttpTransport",
    "McpClient",
    "McpError",
    "McpNamingError",
    "McpTransport",
    "StdioTransport",
    "ToolCallResult",
    "allocate",
    "create_transport",
    "qualify",
    "register_mcp_tools",
    "sanitize",
]

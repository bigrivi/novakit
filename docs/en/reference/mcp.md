# MCP reference

Optional portable MCP client, transports, and tool naming. Requires
`pip install novakit[mcp]`. Import from `novakit.mcp`.

## Client and transports

::: novakit.mcp.McpClient
::: novakit.mcp.McpTransport
::: novakit.mcp.StdioTransport
::: novakit.mcp.HttpTransport
::: novakit.mcp.create_transport
::: novakit.mcp.McpError

`create_transport(config)` builds a `StdioTransport` (command config) or
`HttpTransport` (URL config). `McpClient(server_name, transport,
client_name=..., client_version=...)` sends the injected `clientInfo`
identity on `initialize()`, then offers `list_tools()` and
`call_tool(name, arguments)`. Transport failures raise `McpError`.

## Bridging into a registry

::: novakit.mcp.register_mcp_tools
::: novakit.mcp.ToolCallResult

`register_mcp_tools(registry, client, *, server_name, prefix=True)`
registers every `list_tools` entry in one call (names via `allocate`) and
returns the public names — see [MCP](../guides/mcp.md) for the walkthrough.
`McpClient.call_tool(name, arguments)` flattens content blocks to plain text;
`call_tool_result(name, arguments)` returns the structured `ToolCallResult`
(`content`, `is_error`, `text`) so callers can inspect the server's `isError`
flag themselves.

## Tool naming

::: novakit.mcp.allocate
::: novakit.mcp.qualify
::: novakit.mcp.sanitize
::: novakit.mcp.McpNamingError

`sanitize` normalizes one fragment, `qualify` builds the `server__tool` base
name, and `allocate` returns a unique registry-safe name (short hash on
collision or over `MAX_TOOL_NAME_LENGTH`), deterministically. Unresolvable
collisions raise `McpNamingError`.

# MCP

Install the optional module with `pip install novakit[mcp]`. It provides a
JSON-RPC client, stdio/HTTP transports, and deterministic tool-name allocation
— without choosing servers, settings, or permissions for the host.

## Connecting to a server

```python
from novakit.mcp import McpClient, create_transport

transport = create_transport({"command": "my-mcp-server"})
await transport.connect()
client = McpClient(
    "my-server",
    transport,
    client_name="my-product",
    client_version="1.0",
)
await client.initialize()
tools = await client.list_tools()
```

- `create_transport(config)` (`novakit/mcp/transport.py`) builds a
  `StdioTransport` from `{"command": ...}` or an `HttpTransport` from a URL
  config; both implement the `McpTransport` interface, and failures raise
  `McpError`.
- `McpClient(server_name, transport, client_name=..., client_version=...)`
  sends `initialize` with the injected `clientInfo` identity, then exposes
  `list_tools()` and `call_tool(name, arguments)`.
- Client identity is always caller-supplied: `novakit` never invents a
  product name or version.

## Tool-name allocation

MCP servers can export colliding or over-long tool names. `novakit.mcp.naming`
sanitizes, qualifies, and deterministically allocates registry-safe names:

```python
from novakit.mcp import allocate, qualify, sanitize

print(sanitize("my tool!", "tool"))
print(qualify("server", "tool", prefix=True))
taken = {"edit"}
print(allocate([("server", "tool")], reserved=taken))
```

- `sanitize(part, fallback)` normalizes one name fragment.
- `qualify(server, tool, prefix=True)` builds the `mcp__server__tool` base name.
- `allocate(server_tools, reserved=(), *, unprefixed=())` maps each
  `(server, tool)` pair to a unique name, appending a short hash when the base
  collides or exceeds `MAX_TOOL_NAME_LENGTH`; repeated calls with the same
  inputs are deterministic. Collisions that cannot be resolved raise
  `McpNamingError`.

## Bridging server tools into a registry

`register_mcp_tools(registry, client, *, server_name, prefix=True)` registers
every `list_tools` entry in one call and returns the public names:

```python
from novakit.mcp import register_mcp_tools
from novakit.tools import ToolRegistry

registry = ToolRegistry()
public_names = await register_mcp_tools(registry, client, server_name="my-server")
print(public_names)  # ['mcp__my-server__echo', ...]
print(await registry.call(public_names[0], text="hello"))
```

- Names come from `allocate`, so pre-existing registry tools are never
  shadowed and colliding server tools still resolve deterministically.
- Every bridged tool registers with `from_mcp=True` and `read_only=False`: a
  server's side effects are unknown, so the host must treat them as writes.
- Tool failures (`isError`) and protocol errors (`McpError`) surface as
  failed `ToolResult`s rather than raising out of the call.

## Limiting the server's environment

A stdio server sees only a minimal `PATH` baseline plus explicit `env`
entries by default; the full parent environment (which can leak secrets such
as API keys) is never inherited unless asked. Whitelist what it may see:

```python
transport = create_transport(
    {
        "command": "my-mcp-server",
        "inherit_env": True,
        "env_allow": ["PATH", "HOME"],
        "env": {"MY_SERVER_MODE": "safe"},
    }
)
```

- `inherit_env` (default `False`) toggles full inheritance; `env_allow`
  keeps only the named variables. Either key builds an `EnvPolicy`; without
  both, the child gets the default `EnvPolicy().build()` (a `PATH` baseline
  when the parent has one) plus `env`.
- Explicit `env` entries always win over the policy.
- The same `EnvPolicy` is available to `run_process` via
  `novakit.tasks.EnvPolicy` when host-spawned commands need the same guard.

`ToolRegistry` marks tools arriving from MCP with `from_mcp=True`, which
changes how the call is gated (resolved by name alone) without changing
whether it runs.

## API reference

::: novakit.mcp.McpClient
::: novakit.mcp.McpTransport
::: novakit.mcp.McpTransport
::: novakit.mcp.StdioTransport
::: novakit.mcp.HttpTransport
::: novakit.mcp.create_transport
::: novakit.mcp.allocate
::: novakit.mcp.register_mcp_tools

# MCP

使用 `pip install novakit[mcp]` 安装可选模块。它提供
JSON-RPC 客户端、stdio/HTTP 传输和确定性工具名分配——
不替宿主选择服务器、设置或权限。

## 连接服务器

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

- `create_transport(config)`（`novakit/mcp/transport.py`）从 `{"command": ...}`
  构建 `StdioTransport`，或从 URL 配置构建 `HttpTransport`；
  两者都实现 `McpTransport` 接口，失败时抛出 `McpError`。
- `McpClient(server_name, transport, client_name=..., client_version=...)`
  用注入的 `clientInfo` 身份发送 `initialize`，然后提供
  `list_tools()` 和 `call_tool(name, arguments)`。
- 客户端身份始终由调用方提供：`novakit` 从不虚构产品名或版本。

## 工具名分配

MCP 服务器可能导出冲突或过长的工具名。`novakit.mcp.naming`
对注册表安全的名称做清洗、限定和确定性分配：

```python
from novakit.mcp import allocate, qualify, sanitize

print(sanitize("my tool!", "tool"))
print(qualify("server", "tool", prefix=True))
taken = {"edit"}
print(allocate([("server", "tool")], reserved=taken))
```

- `sanitize(part, fallback)` 规范化单个名称片段。
- `qualify(server, tool, prefix=True)` 构建 `mcp__server__tool` 基名。
- `allocate(server_tools, reserved=(), *, unprefixed=())` 为每个
  `(server, tool)` 二元组分配唯一名称，当基名冲突或超过
  `MAX_TOOL_NAME_LENGTH` 时追加短哈希；
  相同输入的重复调用是确定性的。无法解决的冲突抛出 `McpNamingError`。

## 把服务器工具桥接到注册表

`register_mcp_tools(registry, client, *, server_name, prefix=True)` 一次调用
注册所有 `list_tools` 条目，并返回公开名列表：

```python
from novakit.mcp import register_mcp_tools
from novakit.tools import ToolRegistry

registry = ToolRegistry()
public_names = await register_mcp_tools(registry, client, server_name="my-server")
print(public_names)  # ['mcp__my-server__echo', ...]
print(await registry.call(public_names[0], text="hello"))
```

- 名称来自 `allocate`，因此已有的注册表工具不会被遮蔽，
  冲突的服务器工具仍能确定性解析。
- 所有桥接工具都以 `from_mcp=True`、`read_only=False` 注册：
  服务器的副作用未知，宿主必须将其视为写操作。
- 工具失败（`isError`）和协议错误（`McpError`）都以失败的 `ToolResult`
  形式返回，而不会从调用中抛出。

## 限制服务器的环境变量

stdio 服务器默认只看到最小 `PATH` 基线加显式 `env` 条目；
除非明确要求，否则绝不继承完整父进程环境变量
（完整环境可能泄露 API 密钥等机密）。用白名单限制其可见范围：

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

- `inherit_env`（默认 `False`）控制是否完整继承；`env_allow` 只保留名单中的变量。
  出现任一键即构建 `EnvPolicy`；两个键都不出现时，
  子进程使用默认 `EnvPolicy().build()`（父进程有 `PATH` 时带上）再加 `env`。
- 显式 `env` 条目始终优先于策略覆盖。
- 宿主自启动命令需要同样保护时，可通过 `novakit.tasks.EnvPolicy`
  对 `run_process` 使用同一策略。

`ToolRegistry` 用 `from_mcp=True` 标记来自 MCP 的工具，
这改变调用的门禁方式（仅按名称解析），不改变是否运行。

## API 参考

::: novakit.mcp.McpClient
::: novakit.mcp.McpTransport
::: novakit.mcp.McpTransport
::: novakit.mcp.StdioTransport
::: novakit.mcp.HttpTransport
::: novakit.mcp.create_transport
::: novakit.mcp.allocate
::: novakit.mcp.register_mcp_tools

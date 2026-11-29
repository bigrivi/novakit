# 工具与审批

工具是注册在 `ToolRegistry` 中的普通函数。行为（Behavior）定制
执行过程；审批对其设置门禁。

## 注册工具

使用 `@tool` 装饰器，然后将函数注册到注册表中：

```python
from novakit import ToolRegistry, tool


@tool(name="add", description="Add two numbers.")
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


registry = ToolRegistry()
registry.register(add)
```

`Tool` 携带 `name`、`description`、`func`、`params_schema`，
以及 `read_only`、`concurrent_safe` 和 `from_mcp` 标志。
`ToolRegistry` 还可以复制另一个注册表（`ToolRegistry(source=...)`），
并按名称解析 MCP-backed 工具（`from_mcp`），因为针对内置工具编写的
按参数宿主规则不适用于任意服务器的 schema。

用 `register_direct(..., codemode=True)` 注册仅宿主可见的工具：它仍可
通过 `get()`/`call()` 执行，且 `ToolRegistry(source=...)` 拷贝会保留该
标志，但 `get_schema()` 不会把它暴露给模型。`codemode` 只是模型可见性，
不是执行授权。

## ToolBehavior

用 `set_behavior` 为每个工具绑定横切逻辑：

```python
from novakit.tools import DefaultToolBehavior

registry.set_behavior("add", DefaultToolBehavior())
print(registry.behavior_for("add"))
```

`ToolBehavior` 是一个 `Protocol`，提供钩子用于规范化输入、鉴权
执行、后处理结果和运行成功钩子。`behavior_for(name)`
返回绑定的行为或空操作的 `DefaultToolBehavior`；需要区分“已绑定”
与“默认”时，请使用 `has_behavior(name)`。

## 审批

默认值是进程本地的 `InMemoryApprovalManager`，支持心跳、
中止和会话级授权。订阅 `APPROVAL_REQUIRED` 并显式处理：

```python
from novakit.events import AgentEvent

async def on_event(event, payload):
    if event is AgentEvent.APPROVAL_REQUIRED:
        agent.resolve_approval(payload["request_id"], True)
```

宿主使用的调用形状：

```python
agent.resolve_approval(request_id, approved)
```

当宿主自己持有审批时，通过端口接缝注入不同的策略：

```python
from novakit import AgentOptions
from novakit.agent import AgentPorts

options = AgentOptions(ports=AgentPorts(approval=my_approval_manager))
```

`ApprovalManager` 与 `InMemoryApprovalManager` 位于
`novakit/tools/approval.py`；`AgentPorts` 位于 `novakit/agent/ports.py`。

## 终态配对与防护栏

每个向调用方宣告的工具调用都会收到终态结果、错误、
拒绝或取消结果——在 `ToolInvoker` 内部保证。循环防护栏默认使用
历史宿主只读工具名以保持兼容。
请显式传入自己的集合；一个方便的来源是注册表的
`Tool.read_only` 标志：

```python
from novakit.agent import ToolGuardrails

guardrails = ToolGuardrails(read_tools=frozenset({"read", "search"}))
```

默认集合在 `0.x` 中冻结；修改它属于行为变更，而非补丁修复。

## 嵌套工具调用（宿主桥接）

声明 `turn_context` 参数的工具会收到
`turn_context.invoke_nested(parent_tool_call_id, tool_call, arguments)`。
它通过 `persist=False` 的子 `ToolInvoker`，让一次嵌套调用走与外层相同的
行为/审批/防护栏/取消链：所有嵌套帧都会转发到父事件流，但不会写入模型
会话，只有外层工具结果进入模型上下文。该接缝向后兼容
（`ToolContext.invoke_nested` 默认为 `None`，
`ToolInvoker(persist=True)` 保持现有顺序），适用于 Code Mode 宿主回调等
需要复用 agent 策略、又不污染会话的桥接场景。嵌套 DONE 帧仅用于映射
返回值，绝不转发到父流，因此嵌套 turn 不会提前结束外层 turn。在 `run()`
下嵌套帧还会内联 yield 给只读流的消费者，总线 emit 保持恰好一次
（yield 时不再重发）。

## API 参考

::: novakit.tools.ToolRegistry
::: novakit.tools.tool
::: novakit.tools.ToolBehavior
::: novakit.tools.DefaultToolBehavior
::: novakit.tools.ApprovalManager
::: novakit.tools.InMemoryApprovalManager

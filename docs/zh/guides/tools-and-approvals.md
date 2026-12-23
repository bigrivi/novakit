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

`concurrent_safe` 由回合循环强制执行。工具调用的参数一旦在流中完整，
就会立即开始执行：`concurrent_safe=True` 的调用可以并发重叠；
`concurrent_safe=False` 的调用会等待当前活动调用结束，独占执行，
并阻塞之后的调用直到它完成。宿主还可通过
`AgentPorts(max_tool_concurrency=...)` 给重叠数量设上限：None 为不限，
1 为完全串行。`TOOL_CALL`/`TOOL_RESULT` 事件仍实时发出，
对应的工具消息会先缓冲，待 assistant 消息落库后按声明顺序写入，
保持 assistant 与 tool 的配对关系。

用 `register_direct(..., codemode=True)` 注册仅宿主可见的工具：它仍可
通过 `get()`/`call()` 执行，且 `ToolRegistry(source=...)` 拷贝会保留该
标志，但 `get_schema()` 不会把它暴露给模型。`codemode` 只是模型可见性，
不是执行授权。

## 编写工具

省略 `parameters=`，`@tool` 装饰器会从类型注解和 Google 风格 `Args:`
描述中推断面向模型的 schema：

| 注解 | Schema |
| --- | --- |
| `str` / `int` / `float` / `bool` | `string` / `integer` / `number` / `boolean` |
| `list[T]` | `array`，`items` 一并推断 |
| `dict[str, T]` | `object`，`additionalProperties` 一并推断 |
| `X \| None` / `Optional[X]` | 推断出的 schema，可为空 |
| `Literal[...]` / `Enum` | 取值列表的 `enum` |
| `Annotated[T, "说明"]` | 推断出的 schema，外加 `description` |

- 有默认值的参数为可选，其余为 `required`。
- 无注解的参数宽容地按 `{"type": "string"}` 暴露。
- `turn_context` 与 `session_id` 永不进入 schema：运行时按参数名注入
  （`session_id` 保留其参数名，与 `turn_context` 一致）。
- 显式 `parameters=` 永远优先，`register_direct` 永不推断。
- 不支持的注解，或在 `from __future__ import annotations` 下无法解析
  的注解，会在装饰时直接抛 `ToolDefinitionError`（从 `novakit.tools`
  导出），让错误定义快速失败，而不是泄漏给模型。

`ToolInvoker.execute` 在函数运行前完成校验：

- 缺少 required 参数时直接失败，
  `content="Missing required argument(s): <names>"`，不会走到 `TypeError`。
- 没有 `**kwargs` 的函数，多传的未知参数会被忽略（有 `**kwargs` 则保留），
  不会抛 `TypeError`。

在注册时限定执行时间与审批：

```python
@tool(description="Sleep, then answer.", timeout=0.05)
async def slow() -> str: ...


@tool(description="Deploy the demo app.", requires_approval=True)
def deploy(env: str = "prod") -> str: ...
```

- `timeout=` 会让超时的调用以 `content="Tool timed out after {timeout}s"`
  失败；取消语义不受影响，终态配对保持完整。
- `requires_approval=True`（`register_direct` 同理）在注册时绑定通用的
  `ApprovalRequiredBehavior`，除非之后显式 `set_behavior`（显式永远优先）。
  没有审批管理器时，调用走既有的无 manager 拒绝路径。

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

### 程序化审批回调

非交互式宿主可在 `AgentOptions` 中传入 `approval_handler`，
而不必在事件流上应答 `APPROVAL_REQUIRED`：

```python
from novakit import AgentOptions
from novakit.agent import ApprovalRequest


async def approve(request: ApprovalRequest) -> bool:
    return request.tool_name != "shell"


options = AgentOptions(approval_handler=approve)
```

该回调在 `APPROVAL_REQUIRED` 总线事件发出后作为后台任务运行，
事件负载仍是原始 dict（形状不变），因此与 UI 订阅者可并存。
`ApprovalRequest` 携带 `id`、`tool_call_id`（对应 `toolCallId`）、
`tool_name`（对应 `toolName`）、`command`（默认 `""`），
以及原始负载 `data`（`to_dict()` 返回拷贝；
`from_dict()` 在 `id` 缺失或为空时抛 `ValueError`）。
回调的裁决会 resolve 待审批请求：与手动 `resolve_approval` 竞速时
先到者为准（manager 会丢弃已答复的请求，后到者是无害的 no-op），
回调抛错时拒绝请求（fail-closed），回调被取消时透传且不做裁决。

## 终态配对与防护栏

每个向调用方宣告的工具调用都会收到终态结果、错误、
拒绝或取消结果——在 `ToolInvoker` 内部保证。循环防护栏默认不把任何
工具归为只读（`ToolGuardrails().read_tools` 为空集，因此相同重复调用
仍经 `max_same_call` 熔断）。
请显式传入自己的集合；一个方便的来源是注册表的
`Tool.read_only` 标志：

```python
from novakit.agent import ToolGuardrails

guardrails = ToolGuardrails(read_tools=frozenset({"read", "search"}))
```

空集默认值是 `0.2` 行为变更（此前为冻结的历史宿主集合）；未声明的
工具同样默认 `read_only=False`，因此请显式标记只读工具。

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
::: novakit.tools.ToolDefinitionError
::: novakit.tools.ToolBehavior
::: novakit.tools.DefaultToolBehavior
::: novakit.tools.ApprovalRequiredBehavior
::: novakit.tools.ApprovalManager
::: novakit.tools.ApprovalRequest
::: novakit.tools.InMemoryApprovalManager

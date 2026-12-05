# Agent 参考

公开的 Agent 运行时符号。从 `novakit` 导入核心接口，
从 `novakit.agent` 导入端口、护栏和辅助函数。

## 核心运行时

::: novakit.agent.Agent
::: novakit.agent.AgentOptions
::: novakit.agent.AgentRuntimeDependencies
::: novakit.agent.CoreConfig
::: novakit.agent.CoreAgentConfig
::: novakit.agent.AgentConfig
::: novakit.agent.MissingProviderError

`Agent(config, llm, options=None)` 拥有共享的轮次循环。`AgentOptions`
携带可注入的接缝（`session`、`tools`、`events`、`ports`）；
`AgentRuntimeDependencies` 是在一次运行内部使用的解析后形态。
`CoreAgentConfig` 是仅含四个核心字段的最小配置、不带任何宿主字段，
新代码优先使用它；`AgentConfig` 为兼容保留冻结的宿主超集
（见[兼容面](compat.md)）。当一次请求需要 LLM provider 而 agent
未持有时抛出 `MissingProviderError`。

## 宿主端口

::: novakit.agent.AgentPorts
::: novakit.agent.ports.Compactor

`AgentPorts(compactor=..., approval=..., begin_turn=...)` 注入宿主
行为：`Compactor` 用于上下文压缩，`ApprovalManager` 用于工具
审批策略，`begin_turn` 用于宿主检查点记录。

## 护栏与调用

::: novakit.agent.ToolGuardrails
::: novakit.agent.ToolInvoker

`ToolGuardrails(read_tools=...)` 控制循环行为；请显式传入只读工具
（例如从 `Tool.read_only` 派生）。`ToolInvoker` 执行工具调用，
并保证每一次已宣告的调用都有终态结果、错误、拒绝或取消。

## 会话标题

::: novakit.agent.generate_session_title
::: novakit.agent.build_title_messages
::: novakit.agent.clean_title

`generate_session_title(llm, first_message=..., model=..., session_id=...)`
构建非受信消息提示词，清理 markdown/引号包裹，强制执行
`MAX_TITLE_LENGTH`，并应用一次性超时。失败时返回 `None`，
且从不调度任务或写入标题——宿主决定何时运行以及如何持久化结果。

## Provider 工厂

::: novakit.llm.create_provider
::: novakit.llm.normalize_provider_name
::: novakit.llm.ProviderFactory
::: novakit.llm.ProviderConfigError
::: novakit.llm.LLMProvider.provider_name
::: novakit.agent.Agent.effective_provider

`create_provider(name, api_key=None, base_url=None, providers=None,
**options)` 按（规范化后的）名称构建 provider；未知名称与缺失凭据
抛出 `ProviderConfigError`（一种 `ValueError`）。
`normalize_provider_name` 负责小写化与别名归一
（`openai-response` → `openai-responses`）；`ProviderFactory` 是宿主
通过 `providers={name: factory}` 传入自定义 provider 所用的、可接受
`**options` 的可调用对象（或 provider 类）。
`LLMProvider.provider_name` 是每个 provider 公告的类级别键，
`Agent.effective_provider` 则是实际用于路由的键：显式配置的
`config.provider` 优先，否则取 LLM provider 的 `provider_name`。
`"<provider>:<model>"` 入口、读取的环境变量与自定义 provider 规则
见[配置](../guides/configuration.md)。

## 单次运行

::: novakit.agent.Conversation
::: novakit.agent.RunResult
::: novakit.agent.RunUsage
::: novakit.agent.ToolCallRecord
::: novakit.agent.ErrorInfo

`Agent.run(user_input, session_id=None, price_lookup=None)` 把一次
`chat_stream` 请求的全部帧收集为单个 `RunResult`——轮次循环是共享的，
并未复制。`RunResult` 携带 `text`、`session_id`、`stop_reason`、
`usage`（`RunUsage`：按轮次的 token 合计，未知时为 `None`）、
`tool_calls`（每次已宣告调用一条 `ToolCallRecord`）、`cost`
（除非传入 `price_lookup` 将模型映射到 `novakit.pricing` 的
`input`/`output`/`cache_read` 价格，否则为 `None`）以及 `error`
（成功时为 `None`，否则为 `ErrorInfo(reason, message)`）。
`agent.conversation(session_id=None)` 把 agent 绑定到一个会话 id，
后续轮次无需手工传递；`Conversation.run(...)` 委托给 `Agent.run`
并接管结果的 session id，`Conversation.stream(...)` 则原样重放
`chat_stream` 帧。与 `chat_stream` 一样，每个 agent 一次只支持一个请求。

## 类型化流

`Agent.stream(...)` 是 `chat_stream` 之上的薄适配层：每一帧
`(AgentEvent, data)` 都经 `map_frame` 映射，因此轮次循环、总线行为、
帧顺序与载荷都不变：

```python
agent.stream(user_input, session_id=None, attachments=None, workspace_dir=None,
             project_id=None, message_variant=None, display_text=None,
             regenerate=False, include_lifecycle=False)
```

`LIFECYCLE_EVENTS` 中的帧（turn/text/reasoning 的起止标记）本身不带
内容，默认跳过；传入 `include_lifecycle=True` 即可改为以 `RawEvent`
形式接收。`SESSION` 恒以 `SessionStarted` 呈现，不受默认过滤影响。
没有专用类型的帧映射为 `RawEvent`，因此不会丢失任何事件。

```python
import asyncio

from novakit import Agent, CoreAgentConfig
from novakit.events.typed import Done, TextDelta
from novakit.testing import ScriptedProvider, Turn


async def main() -> None:
    agent = Agent(CoreAgentConfig(model="demo"), ScriptedProvider([Turn.text("hi")]))
    async for event in agent.stream("Hello"):
        if isinstance(event, TextDelta):
            print(event.content, end="")
        elif isinstance(event, Done):
            print(f"\nstop: {event.reason}")


asyncio.run(main())
```

::: novakit.events.typed

类型化词汇表：`TextDelta` / `ReasoningDelta` 流式分片，
`ToolCallEvent` / `ToolInputStart` / `ToolInputDelta` / `ToolInputEnd` /
`ToolInputError` / `ToolResultEvent` 工具帧，`SessionStarted`、`Retry`、
`CompactionEvent`、`ApprovalRequired` / `ApprovalHeartbeat` /
`ApprovalResult`，终态 `Done` / `Error`，兜底 `RawEvent`，以及联合类型
`TypedAgentEvent`、`LIFECYCLE_EVENTS` 与逐帧映射函数 `map_frame`。

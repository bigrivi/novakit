# 快速上手

本页先构建真实智能体，再给出离线备选。真实路径需要在环境变量中配置
provider 密钥（下例为 `OPENAI_API_KEY`）；离线路径什么都不需要。

## 真实 provider

用 `create_provider` 自己构建 provider——`api_key` 与 `base_url` 由你定义——
再交给 `Agent.from_model`。`run()` 把一次请求收敛为单个 `RunResult`：

```python
import asyncio
import os
from datetime import UTC, datetime

from novakit import Agent
from novakit.llm import create_provider
from novakit.tools import tool


@tool(description="Return the current UTC time in ISO 8601.")
def current_time() -> str:
    """Return the current UTC time."""
    return datetime.now(UTC).isoformat()


async def main() -> None:
    # provider 由你自己定义：密钥从哪里读、用哪个端点（base_url 可选，
    # 供网关/代理使用）。
    api_key = os.environ["OPENAI_API_KEY"]
    base_url = os.getenv("OPENAI_BASE_URL")
    llm = create_provider("openai", api_key=api_key, base_url=base_url)
    agent = Agent.from_model("gpt-4o-mini", llm=llm, tools=[current_time])
    result = await agent.run("What time is it? Call current_time to find out.")
    print(result.text)


asyncio.run(main())
```

想要一行版？`Agent.from_model("openai:gpt-4o-mini", tools=[current_time])`
会根据 `"<provider>:<model>"` 前缀和 `OPENAI_API_KEY` 自动构建 provider。

各 provider 读取的环境变量见[配置](../guides/configuration.md)。
`examples/01_quickstart.py` 是更完整的版本：注册同样的工具，流式输出首轮，
并在同一会话中继续追问。

## 无需密钥的离线版

没有密钥或网络？下面的例子运行一个完整的内存智能体，无需文件和数据库。
它使用 `novakit.llm` 中的 `FakerLLMProvider`，为测试和示例回放
确定性的脚本化轮次：

```python
import asyncio

from novakit import Agent, AgentConfig
from novakit.llm import FakerLLMProvider


async def main() -> None:
    agent = Agent(
        AgentConfig(model="fake", max_iterations=4),
        FakerLLMProvider(seed=1),
    )
    async for event, payload in agent.chat_stream("Hello"):
        print(event, payload)


asyncio.run(main())
```

调用 `chat_stream("Hello")` 时会发生什么：

1. 智能体解析或创建会话（默认：归属于当前 `Agent` 实例的 `InMemorySession`）。
2. 持久化用户消息。
3. 构建提供商消息并消费模型流。
4. 工具参数在流中一旦完整就立即执行：独立调用并发运行，
   `concurrent_safe=False` 的调用独占运行。
5. 缓冲工具消息，先持久化助手消息，再按声明顺序写入工具结果，
   然后重复，直到完成、需要输入、执行停止，或达到 `max_iterations`。

## 值得了解的默认值

- 默认会话仅存在于内存中。不会向 `HOME`、`NOVA_HOME` 或 `~/.nova` 写入任何内容，
  也不会打开数据库连接。
- 每个向调用方宣告的工具调用都会收到终态结果、错误、拒绝或取消——
  `novakit` 在其 `ToolInvoker` 内部保证终态配对。
- `AgentConfig(model="fake", max_iterations=4)` 只用到四个
  `CoreConfig` 字段（`model`、`provider`、`max_iterations`、
  `reasoning_effort`）；其余 `AgentConfig` 字段是核心忽略的宿主
  兼容字段。见[配置](../guides/configuration.md)。

## 用 `Agent.run()` 一问一答

流式帧是全控制路径。当只需要一个答案时，`run()` 把同一组帧收敛为单个
`RunResult`——轮次循环是共用的，没有复制：

```python
result = await agent.run("Hello")
print(result.text)          # 最终答案（模型无文本时为 ""）
print(result.session_id)    # 传给下一轮以继续同一会话
print(result.stop_reason)   # "completed" | "requires_input" | "stopped"
                            # | "max_iterations" | "error"
print(result.usage)         # RunUsage：各轮 token 合计；某字段在没有任何
                            # 轮次上报时为 None（未知，不是 0）
print(result.tool_calls)    # [ToolCallRecord(name, arguments, content, success)]
print(result.cost)          # 不传 price_lookup 时为 None
print(result.error)         # 成功时为 None，否则为 ErrorInfo(reason, message)
```

`cost` 需要 `config.model` 的价格表（`novakit.pricing` 的 `input`、
`output`、`cache_read` 键）；只有手头有价格时才传 `price_lookup`。
`Conversation` 代为记住会话 id，调用方无需手动传递：

```python
chat = agent.conversation()
first = await chat.run("Hello")
second = await chat.run("And then?")   # 与 first 同一会话
async for event, payload in chat.stream("Once more"):
    ...
```

与 `chat_stream` 一样，每个智能体一次只支持一个请求。

## 接下来去哪里

- [配置](../guides/configuration.md)——`CoreConfig` / `AgentConfig` 划分
- [会话](../guides/sessions.md)——持久化与消息模型
- [工具与审批](../guides/tools-and-approvals.md)——注册工具并设置门禁

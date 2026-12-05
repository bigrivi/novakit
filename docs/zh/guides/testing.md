# 用 ScriptedProvider 测试智能体

`novakit.testing.ScriptedProvider` 是 `LLMProvider` 端口
（`novakit/llm/provider.py`）的确定性测试替身。它不从请求内容推导回复，
而是按固定脚本回放——每次模型调用对应一个 `Turn`，
因此测试可以锁定精确的事件序列，无需网络，也不依赖提示词措辞。

```python
from novakit.testing import ScriptedProvider, Turn

llm = ScriptedProvider(
    [
        Turn.tool_call("read", {"filePath": "a.txt"}),
        Turn.text("done"),
    ]
)
```

## 编写脚本

每个工厂方法构造一次模型调用的事件：

- `Turn.text("hi")` ——依次产生 `TextDelta` 和 `Done(content="hi")`。
- `Turn.tool_call("read", {"filePath": "a.txt"})` ——产生一个 `ToolCall`
 （id 自动生成为 `call_scripted_NNNN`，参数经 JSON 编码），
  然后是 `Done(content="", tool_calls=[...])`。
- `Turn.tool_calls(("a", {...}), ("b", {...}))` ——一轮内产生多个调用，
  最后由一个携带全部调用的 `Done` 收尾。空参数可传 `None`。
- `Turn.error("boom")` ——只产生一个 `Error(message="boom")`。
- `Turn.reasoning_then_text("let me think", "answer")` ——依次产生
  `ReasoningDelta`、`TextDelta` 和 `Done`。

## 断言请求

每次模型调用都会按调用顺序记录在 `llm.requests` 中，
每条是 `ScriptedRequest`（字段 `messages`、`tools`、`model`）：

```python
assert len(llm.requests) == 2
assert llm.requests[0].tools is not None  # 模型看到了工具 schema
```

## 脚本耗尽

当智能体的模型调用次数超过脚本长度时，provider 会抛出 `RuntimeError`，
指明第几次调用和脚本共几项
（例如 `model call #3 but the script holds only 2 turn(s)`）。
编写脚本时要为每一轮预期的调用留出位置，包括工具结果返回后的后续一轮。

`abort_event` 若已置位，流以 `Done(aborted=True)` 结束，
且不消耗脚本轮次，与真实 provider 的中止行为一致。

## ScriptedProvider 与 Faker 的分工

- `FakerLLMProvider`（`novakit/llm/faker.py`）根据请求内容推导确定性回复。
  适用于只需要“一个像样的回复”的测试——演示、冒烟、会话链路。
- `ScriptedProvider` 忽略请求、逐字回放精确事件。适用于必须锁定
  工具调用参数、错误路径或多轮流程的测试。它永不改变；
  本模块不修改 `FakerLLMProvider`。

`count_tokens` 使用共享的离线 `estimate_tokens_by_type` 启发式算法
（无网络），`chat()` 直接汇总本 provider 自己的 `chat_stream`，
因此流式与非流式共用同一套事件构造实现。

## pytest 示例

```python
import pytest

from novakit import Agent, AgentConfig, AgentOptions
from novakit.events import AgentEvent
from novakit.testing import ScriptedProvider, Turn


@pytest.mark.asyncio
async def test_tool_round_trip():
    llm = ScriptedProvider(
        [
            Turn.tool_call("read", {"filePath": "a.txt"}),
            Turn.text("done"),
        ]
    )
    agent = Agent(
        AgentConfig(model="test", max_iterations=3),
        llm,
        options=AgentOptions(tools=registry),
    )
    frames = [frame async for frame in agent.chat_stream("please read a.txt")]
    assert frames[-1][0] is AgentEvent.DONE
    assert frames[-1][1]["content"] == "done"
    assert len(llm.requests) == 2
```

## API 参考

::: novakit.testing.Turn
::: novakit.testing.ScriptedRequest
::: novakit.testing.ScriptedProvider

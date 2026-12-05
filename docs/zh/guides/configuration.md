# 配置

运行时依赖于 `novakit/agent/config.py` 中定义的窄 `CoreConfig` 协议。
`AgentConfig` 是为宿主兼容保留的具体超集；完整的核心/宿主字段表与迁移说明
见[兼容面](../reference/compat.md)。

## 四个核心字段

```python
from novakit import CoreConfig
```

`CoreConfig` 是一个运行时可检查的 `Protocol`，恰好包含四个属性：

| 字段 | 类型 | 含义 |
| ----- | ---- | ------- |
| `model` | `str` | 本次运行的模型键 |
| `provider` | `str` | 提供商键（例如 `"ollama"`、`"openai"`） |
| `max_iterations` | `int` | 每次请求的模型轮次上限；默认为 `100`，仅在需要约束长工具循环时才需设置 |
| `reasoning_effort` | `str \| None` | 推理强度；`None` 表示“采用模型配置声明的值” |

独立核心只读取这四个字段。

## AgentConfig：核心加冻结的宿主字段

```python
from novakit import AgentConfig

config = AgentConfig(model="my-model", provider="my-provider", max_iterations=10)
```

`AgentConfig` 是一个字段顺序在 `0.x` 中**冻结**的数据类（冻结原因见
[兼容面](../reference/compat.md)）。删除
或重排字段属于重大变更，且不得向其中添加新的宿主字段：

| 字段 | 归属 | 含义 |
| ----- | ----- | ------- |
| `model` / `provider` / `max_iterations` / `reasoning_effort` | 核心 | 由轮次循环读取 |
| `max_tokens` / `temperature` / `tools` / `memory_review_interval` / `shell_review` / `permission_mode` / `shell_read_only` | 宿主 | 为兼容保留；核心忽略 |

## 宿主自定义配置

新的宿主应依赖 `CoreConfig` 形状的对象，而不是扩展
`AgentConfig`。任何具有这四个属性的对象都满足协议，
可直接传给 `Agent`：

```python
from dataclasses import dataclass


@dataclass
class MyConfig:
    model: str = "my-model"
    provider: str = "my-provider"
    max_iterations: int = 10
    reasoning_effort: str | None = None
```

宿主特有设置应放在自己的配置类型中，而不是加入 `AgentConfig`。

## 两种构造入口

路径 1 —— 用 `"<provider>:<model>"` 字符串一行构造。前缀形式经由
`create_provider` 构建 provider（凭据来自下表环境变量）；构造是同步的，
不产生网络请求：

```python
from novakit import Agent

agent = Agent.from_model("anthropic:claude-sonnet-4-5")
```

### `"<provider>:<model>"` 字符串格式

字符串在**第一个** `":"` 处切分：前段是 provider 名（去除首尾空白并转
小写），后段是模型 id，可以包含 `"/"`（如网关风格的
`"openai:vendor/gpt-4o-mini"`），但不能再包含 `":"`。

支持的 provider 前缀：

| 前缀 | 构建的 provider |
| ---- | -------------- |
| `openai` | OpenAI Chat Completions |
| `openai-responses` / `openai-response` | OpenAI Responses（复数为规范单数名的别名） |
| `anthropic` | Anthropic Messages |
| `ollama` | Ollama |

```python
Agent.from_model("openai:gpt-4o-mini")
Agent.from_model("openai-responses:gpt-4o")
Agent.from_model("ollama:llama3.1")
```

规则与失败情形：

- 未知前缀抛 `ProviderConfigError`，错误信息列出支持的 provider 名；
- 前缀为空（`":model"`）或模型名为空（`"openai:"`）抛 `ValueError`；
- 既无前缀也未传 `llm=` 时无从构建 provider：抛 `ValueError`，信息列出
  支持的 provider 名与两种调用写法；
- 传了 `llm=` 时，`model` 可以是**裸模型名**（不带前缀，如
  `Agent.from_model("gpt-4o-mini", llm=llm)`），此时不读取任何环境变量；
  若同时带前缀，前缀必须与 `llm.provider_name` 归一化后一致（两种
  Responses 拼写视为相等），否则抛同时含两个值的 `ValueError`；一致时
  前缀被忽略。

路径 2 —— 显式构造，完全可控。传入现成的 provider，
构造时不读取任何环境变量：

```python
from novakit import Agent, CoreAgentConfig
from novakit.llm import create_provider

provider = create_provider("ollama", base_url="http://localhost:11434")
agent = Agent(CoreAgentConfig(model="llama3.1"), provider)
```

## Agent.create：扁平显式组装入口

`Agent.create(config, llm, **parts)` 把 `AgentOptions` 的每个字段镜像为
同名同类型的扁平关键字，并整体转交为一个 `AgentOptions`：

```python
from novakit import Agent, CoreAgentConfig
from novakit.testing import ScriptedProvider

agent = Agent.create(
    CoreAgentConfig(model="llama3.1"),
    ScriptedProvider([]),
    system_prompt="You are brief.",
    agent_key="worker-1",
)
```

`system_prompt`/`agent_key` 以 `None` 表示“沿用 `AgentOptions` 默认值”
（`""` / `DEFAULT_AGENT_KEY`），因此显式空串仍可表达；`missing_session`
默认 `"create"`，与 `AgentOptions` 完全一致，直接透传。该入口没有
`options=` 参数：已持有完整 `AgentOptions` 的调用方继续使用
`Agent(config, llm, options=...)`。

### 三个入口如何选择

| 入口 | 适用场景 |
| ----- | -------- |
| `Agent(config, llm, options=...)` | 已持有完整的 `AgentOptions` |
| `Agent.create(config, llm, **parts)` | 显式组装各部件，希望一次扁平调用完成 |
| `Agent.from_model(...)` | 从 `"<provider>:<model>"` 字符串出发，由 SDK 读环境变量、合并 `tools` + `system_prompt` 并做冲突检查 |

子类上调用 `Agent.create(...)` 返回该子类实例，前提是子类保持与
`Agent.__init__` 兼容的签名。

### 环境变量

`create_provider`（路径 1 经由它）只读取以下变量，且仅在对应参数为
`None` 时读取（显式传参绝不读环境）：

| 变量 | 用途 |
| -------- | ------- |
| `OPENAI_API_KEY` | `openai`、`openai-response`（必填） |
| `ANTHROPIC_API_KEY` | `anthropic`（必填） |
| `OPENAI_BASE_URL` | `openai`、`openai-response` 地址覆盖 |
| `ANTHROPIC_BASE_URL` | `anthropic` 地址覆盖 |
| `OLLAMA_BASE_URL` | `ollama` 地址覆盖 |

Ollama 不需要 key。云端 provider 缺 key 时抛 `ProviderConfigError`
（`ValueError` 子类），消息中写明缺失的变量名。不读取其他任何环境
（`HOME`、`~/.nova` 等一律不读）。

### 自定义 Provider

自定义 provider 通过 `providers={名字: 工厂}` 映射传给
`create_provider` 或 `Agent.from_model`。最小自定义 provider 继承
`LLMProvider`，设置 `provider_name` 类属性，并实现
`chat` / `chat_stream` / `count_tokens`：

```python
from novakit.llm import LLMProvider


class MyProvider(LLMProvider):
    provider_name = "my-provider"

    async def chat(self, messages, model="my-model", **kwargs):
        ...

    async def chat_stream(self, messages, model="my-model", **kwargs):
        ...

    async def count_tokens(self, text, model=None):
        ...
```

```python
from novakit import Agent
from novakit.llm import create_provider

provider = create_provider("my-provider", providers={"my-provider": MyProvider})
agent = Agent.from_model("my-provider:my-model", providers={"my-provider": MyProvider})
```

约定：

- 自定义路径绝不读环境变量。`api_key` / `base_url` 仅在显式传入时才
  到达工厂；不传时工厂收到的关键字里根本没有这两项。
- 工厂是任何接受 `**options` 的可调用对象或 provider 类。工厂若不接受
  多余参数，其 `TypeError` 会直接暴露出来。
- 映射优先于内置：映射 `"openai"` 会替换掉 OpenAI provider，请谨慎使用。
- 已持有现成实例时跳过映射，直接传 `llm=`
  （`Agent.from_model("my-provider:my-model", llm=inst)` —— 前缀只需与
  `inst.provider_name` 一致）；需要 SDK 代为构造时（凭据/选项走
  `provider_options`）才用 `providers=`。

## 有效 provider

`Agent.effective_provider` 是实际用于路由、启动日志和工具上下文的键：
`config.provider` 非空时用它，否则用 LLM provider 的 `provider_name`
（两者都空则为 `""`）。两者都非空且不一致时，构造期记一条 warning
（写明两个值），并保留显式配置。`CoreAgentConfig` 的 `provider` 默认
为 `""`，正是为了让 provider 自己报上名字，除非显式覆盖。

## API 参考

::: novakit.agent.AgentConfig
::: novakit.agent.CoreAgentConfig
::: novakit.agent.CoreConfig

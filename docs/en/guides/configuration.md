# Configuration

The runtime depends on the narrow `CoreConfig` protocol defined in
`novakit/agent/config.py`. `AgentConfig` is a concrete superset kept for host
compatibility; the full core/host field table and migration notes live in the
[Compatibility surface](../reference/compat.md).

## The four core fields

```python
from novakit import CoreConfig
```

`CoreConfig` is a runtime-checkable `Protocol` with exactly four attributes:

| Field | Type | Meaning |
| ----- | ---- | ------- |
| `model` | `str` | Model key for this run |
| `provider` | `str` | Provider key (e.g. `"ollama"`, `"openai"`) |
| `max_iterations` | `int` | Per-request model-turn cap; defaults to `100`, so it only needs setting when bounding long tool loops |
| `reasoning_effort` | `str \| None` | Reasoning level; `None` means "whatever the model config declares" |

Only these four fields are read by the standalone core.

## AgentConfig: core plus frozen host fields

```python
from novakit import AgentConfig

config = AgentConfig(model="my-model", provider="my-provider", max_iterations=10)
```

`AgentConfig` is a dataclass whose field order is **frozen in `0.x`** (see the
[Compatibility surface](../reference/compat.md) for the freeze rationale).
Removing or reordering fields is a major change, and new host fields must not
be added to it:

| Field | Owner | Meaning |
| ----- | ----- | ------- |
| `model` / `provider` / `max_iterations` / `reasoning_effort` | core | Read by the turn loop |
| `max_tokens` / `temperature` / `tools` / `memory_review_interval` / `shell_review` / `permission_mode` / `shell_read_only` | host | Kept for compatibility; ignored by core |

## Host-defined config

New hosts should depend on a `CoreConfig`-shaped object instead of extending
`AgentConfig`. Any object with the four attributes satisfies the protocol and
can be passed directly to `Agent`:

```python
from dataclasses import dataclass


@dataclass
class MyConfig:
    model: str = "my-model"
    provider: str = "my-provider"
    max_iterations: int = 10
    reasoning_effort: str | None = None
```

Keep host-specific settings in your own configuration type rather than adding
them to `AgentConfig`.

## Two construction entries

Path 1 — one line from a `"<provider>:<model>"` string. The prefix form
builds the provider via `create_provider` (credentials come from the
environment listed below); construction is synchronous and makes no network
requests:

```python
from novakit import Agent

agent = Agent.from_model("anthropic:claude-sonnet-4-5")
```

### The `"<provider>:<model>"` format

The string is split at the **first** `":"`. The part before it is the
provider name (stripped and lowercased); everything after it is the model id,
which may contain `"/"` (gateway-style ids such as
`"openai:vendor/gpt-4o-mini"`) but not another `":"`.

Supported provider names:

| Prefix | Provider built |
| ------ | -------------- |
| `openai` | OpenAI Chat Completions |
| `openai-responses` / `openai-response` | OpenAI Responses (plural is an alias of the canonical singular) |
| `anthropic` | Anthropic Messages |
| `ollama` | Ollama |

```python
Agent.from_model("openai:gpt-4o-mini")
Agent.from_model("openai-responses:gpt-4o")
Agent.from_model("ollama:llama3.1")
```

Rules and failure modes:

- An unknown prefix raises `ProviderConfigError` listing the supported names.
- An empty prefix (`":model"`) or empty model (`"openai:"`) raises
  `ValueError`.
- With neither a prefix nor `llm=` there is nothing to build a provider from:
  `ValueError` naming the supported providers and both spellings of the call.
- When `llm=` is given, `model` may be a **bare model name** with no prefix
  (`Agent.from_model("gpt-4o-mini", llm=llm)`); no environment is read. If a
  prefix is also given it must match `llm.provider_name` after normalization
  (the two Responses spellings count as equal), otherwise `ValueError` naming
  both values; a matching prefix is simply ignored.

Path 2 — explicit construction for full control. Pass a ready-made provider
and no environment is read at all:

```python
from novakit import Agent, CoreAgentConfig
from novakit.llm import create_provider

provider = create_provider("ollama", base_url="http://localhost:11434")
agent = Agent(CoreAgentConfig(model="llama3.1"), provider)
```

## Agent.create: flat explicit-parts entry

`Agent.create(config, llm, **parts)` mirrors every `AgentOptions` field as a
flat keyword (same names, same types) and forwards them as one `AgentOptions`:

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

`system_prompt`/`agent_key` take `None` to mean "use the `AgentOptions`
default" (`""` / `DEFAULT_AGENT_KEY`), so an explicit empty string stays
expressible; `missing_session` defaults to `"create"` exactly like
`AgentOptions`. There is no `options=` parameter: callers who already hold a
full `AgentOptions` keep using `Agent(config, llm, options=...)`.

### Which entry to use

| Entry | Use when |
| ----- | -------- |
| `Agent(config, llm, options=...)` | You already hold a complete `AgentOptions` |
| `Agent.create(config, llm, **parts)` | You assemble explicit parts and want one flat call |
| `Agent.from_model(...)` | You start from a `"<provider>:<model>"` string and let the SDK read the environment / merge `tools` + `system_prompt` with conflict checks |

`Agent.create(...)` on a subclass returns that subclass, as long as the
subclass keeps the `Agent.__init__` signature.

### Environment variables

`create_provider` — and path 1 through it — reads only these variables, and
only when the matching argument is `None` (an explicit argument never reads
the environment):

| Variable | Used by |
| -------- | ------- |
| `OPENAI_API_KEY` | `openai`, `openai-response` (required) |
| `ANTHROPIC_API_KEY` | `anthropic` (required) |
| `OPENAI_BASE_URL` | `openai`, `openai-response` endpoint override |
| `ANTHROPIC_BASE_URL` | `anthropic` endpoint override |
| `OLLAMA_BASE_URL` | `ollama` endpoint override |

Ollama needs no key. A cloud provider without a key raises
`ProviderConfigError` (a `ValueError`) naming the missing variable. No other
environment — `HOME`, `~/.nova`, or otherwise — is ever read.

### Custom providers

A custom provider is a `providers={name: factory}` mapping passed to
`create_provider` or `Agent.from_model`. The minimal custom provider
subclasses `LLMProvider`, sets the `provider_name` class attribute, and
implements `chat` / `chat_stream` / `count_tokens`:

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

Conventions:

- The custom path never reads the environment. `api_key` / `base_url`
  reach the factory only when passed explicitly; without them the
  factory's keywords simply have no `api_key` / `base_url` entry.
- A factory is any `**options`-accepting callable or provider class. A
  factory that takes no extra parameters surfaces `TypeError` itself.
- A mapped name wins over the built-ins: mapping `"openai"` replaces the
  OpenAI provider, so do that only deliberately.
- When you already hold a ready instance, skip the mapping and pass
  `llm=` directly (`Agent.from_model("my-provider:my-model", llm=inst)` —
  the prefix only has to match `inst.provider_name`); use `providers=`
  when the SDK should construct the provider (credentials/options from
  `provider_options`).

## Effective provider

`Agent.effective_provider` is the key actually used for routing, start-up
logs, and tool context: the explicit `config.provider` when set, otherwise
the LLM provider's `provider_name` (`""` when neither names one). A
set-but-different pair logs one warning at construction naming both values
and keeps the explicit config value. `CoreAgentConfig` defaults `provider`
to `""` precisely so the provider names itself unless overridden.

## API reference

::: novakit.agent.AgentConfig
::: novakit.agent.CoreAgentConfig
::: novakit.agent.CoreConfig

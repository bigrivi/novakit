# Quickstart

This page builds a real agent first, then shows the offline fallback. The real
path needs a provider key in the environment (`OPENAI_API_KEY` below); the
offline path needs nothing.

## Real provider

Build the provider yourself with `create_provider` — `api_key` and `base_url`
are yours to define — then hand it to `Agent.from_model`. `run()` collects one
request into a single `RunResult`:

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
    # The provider is yours to define: where the key comes from and which
    # endpoint to talk to (base_url is optional, for gateways/proxies).
    api_key = os.environ["OPENAI_API_KEY"]
    base_url = os.getenv("OPENAI_BASE_URL")
    llm = create_provider("openai", api_key=api_key, base_url=base_url)
    agent = Agent.from_model("gpt-4o-mini", llm=llm, tools=[current_time])
    result = await agent.run("What time is it? Call current_time to find out.")
    print(result.text)


asyncio.run(main())
```

Prefer one line? `Agent.from_model("openai:gpt-4o-mini", tools=[current_time])`
builds the provider from the `"provider:model"` prefix and `OPENAI_API_KEY`
for you.

See [Configuration](../guides/configuration.md) for the environment variables
each provider reads. `examples/01_quickstart.py` is the fuller version: it
registers the same tool, streams the first turn, and reuses the session for a
follow-up.

## Offline without a key

No key or network? This runs a complete in-memory agent with no files and no
database. It uses `FakerLLMProvider` from `novakit.llm`, which replays
deterministic scripted turns for tests and examples:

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

What happens on `chat_stream("Hello")`:

1. The agent resolves or creates a session (default: `InMemorySession` owned by
   this `Agent` instance).
2. It persists the user message.
3. It builds provider messages and consumes the model stream.
4. It executes each complete tool call as soon as its arguments arrive, running
   independent calls concurrently and `concurrent_safe=False` calls alone.
5. It buffers tool messages, persists the assistant message, flushes tool
   results in declaration order, then repeats until completion, input is
   required, execution stops, or `max_iterations` is reached.

## Defaults worth knowing

- The default session lives only in memory. Nothing is written to `HOME`,
  `NOVA_HOME`, or `~/.nova`, and no database connection is opened.
- Every tool call announced to the caller receives a terminal result, error,
  rejection, or cancellation — `novakit` guarantees terminal pairing inside
  its `ToolInvoker`.
- `AgentConfig(model="fake", max_iterations=4)` only exercises the four
  `CoreConfig` fields (`model`, `provider`, `max_iterations`,
  `reasoning_effort`); the remaining `AgentConfig` fields are host
  compatibility fields the core ignores. See
  [Configuration](../guides/configuration.md).

## One-shot runs with `Agent.run()`

Streaming frames is the full-control path. When one answer is enough, `run()`
collects the same frames into a single `RunResult` — the turn loop is shared,
not duplicated:

```python
result = await agent.run("Hello")
print(result.text)          # final answer ("" when the model said nothing)
print(result.session_id)    # reuse for a follow-up turn
print(result.stop_reason)   # "completed" | "requires_input" | "stopped"
                            # | "max_iterations" | "error"
print(result.usage)         # RunUsage: per-turn token totals; a field is
                            # None when no turn reported it (unknown, not zero)
print(result.tool_calls)    # [ToolCallRecord(name, arguments, content, success)]
print(result.cost)          # None unless price_lookup is given
print(result.error)         # None on success, else ErrorInfo(reason, message)
```

`cost` needs a price table for `config.model` (keys `input`, `output`,
`cache_read` from `novakit.pricing`); pass `price_lookup` only when you have
one. `Conversation` keeps the session id across turns so callers do not have
to:

```python
chat = agent.conversation()
first = await chat.run("Hello")
second = await chat.run("And then?")   # same session as first
async for event, payload in chat.stream("Once more"):
    ...
```

Like `chat_stream`, one request at a time per agent is the supported mode.

## Where to go next

- [Configuration](../guides/configuration.md) — the `CoreConfig` / `AgentConfig` split
- [Sessions](../guides/sessions.md) — persistence and message models
- [Tools and approvals](../guides/tools-and-approvals.md) — registering and gating tools

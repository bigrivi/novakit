# Agent reference

Public agent runtime symbols. Import from `novakit` for the core surface and
from `novakit.agent` for ports, guardrails, and helpers.

## Core runtime

::: novakit.agent.Agent
::: novakit.agent.AgentOptions
::: novakit.agent.AgentRuntimeDependencies
::: novakit.agent.CoreConfig
::: novakit.agent.CoreAgentConfig
::: novakit.agent.AgentConfig
::: novakit.agent.MissingProviderError

`Agent(config, llm, options=None)` owns the shared turn loop. `AgentOptions`
carries the injectable seams (`session`, `tools`, `events`, `ports`);
`AgentRuntimeDependencies` is the resolved form used inside a run.
`CoreAgentConfig` is the minimal config with only the four core fields and
no host fields — prefer it for new code; `AgentConfig` keeps the frozen host
superset for compatibility (see the [Compatibility surface](compat.md)).
`MissingProviderError` is raised when a request needs an LLM provider but
the agent holds none.

## Host ports

::: novakit.agent.AgentPorts
::: novakit.agent.ports.Compactor

`AgentPorts(compactor=..., approval=..., begin_turn=...)` injects host
behavior: `Compactor` for context compaction, `ApprovalManager` for tool
approval policy, and `begin_turn` for host checkpoint recording.

## Guardrails and invocation

::: novakit.agent.ToolGuardrails
::: novakit.agent.ToolInvoker

`ToolGuardrails(read_tools=...)` gates loop behavior; pass read tools
explicitly (e.g. derived from `Tool.read_only`). `ToolInvoker` executes tool
calls and guarantees a terminal result, error, rejection, or cancellation for
every announced call.

## Session titles

::: novakit.agent.generate_session_title
::: novakit.agent.build_title_messages
::: novakit.agent.clean_title

`generate_session_title(llm, first_message=..., model=..., session_id=...)`
builds the untrusted-message prompt, cleans markdown/quote wrappers, enforces
`MAX_TITLE_LENGTH`, and applies a one-shot timeout. It returns `None` on
failure and never schedules work or writes a title — the host decides when to
run it and how to persist the result.

## Provider factory

::: novakit.llm.create_provider
::: novakit.llm.normalize_provider_name
::: novakit.llm.ProviderFactory
::: novakit.llm.ProviderConfigError
::: novakit.llm.LLMProvider.provider_name
::: novakit.agent.Agent.effective_provider

`create_provider(name, api_key=None, base_url=None, providers=None,
**options)` builds a provider by (normalized) name; unknown names and
missing credentials raise `ProviderConfigError` (a `ValueError`).
`normalize_provider_name` lowercases/aliases the name
(`openai-response` → `openai-responses`); `ProviderFactory` is the
`**options`-accepting callable (or provider class) hosts pass via
`providers={name: factory}` for custom providers. `LLMProvider.provider_name`
is the class-level key each provider advertises, and
`Agent.effective_provider` is the key actually used for routing: the explicit
`config.provider` when set, otherwise the LLM provider's `provider_name`.
See [Configuration](../guides/configuration.md) for the `"<provider>:<model>"`
entries, the environment variables read, and the custom-provider rules.

## One-shot runs

::: novakit.agent.Conversation
::: novakit.agent.RunResult
::: novakit.agent.RunUsage
::: novakit.agent.ToolCallRecord
::: novakit.agent.ErrorInfo

`Agent.run(user_input, session_id=None, price_lookup=None)` collects the
frames of one `chat_stream` request into a single `RunResult` — the turn loop
is shared, not duplicated. `RunResult` carries `text`, `session_id`,
`stop_reason`, `usage` (`RunUsage`: per-turn token totals, `None` when
unknown), `tool_calls` (`ToolCallRecord` per announced call), `cost` (`None`
unless `price_lookup` maps the model to `input`/`output`/`cache_read` prices
from `novakit.pricing`), and `error` (`None` on success, else
`ErrorInfo(reason, message)`). `agent.conversation(session_id=None)` binds
the agent to one session id so follow-up turns do not pass it by hand;
`Conversation.run(...)` delegates to `Agent.run` and adopts the result's
session id, while `Conversation.stream(...)` re-yields `chat_stream` frames
untouched. Like `chat_stream`, one request at a time per agent is the
supported mode.

## Typed streaming

`Agent.stream(...)` is a thin adapter over `chat_stream`: every
`(AgentEvent, data)` frame is mapped with `map_frame`, so the turn loop, bus
behavior, frame sequence, and payloads are unchanged:

```python
agent.stream(user_input, session_id=None, attachments=None, workspace_dir=None,
             project_id=None, message_variant=None, display_text=None,
             regenerate=False, include_lifecycle=False)
```

Frames in `LIFECYCLE_EVENTS` (turn/text/reasoning start/end markers) carry no
content and are skipped by default; pass `include_lifecycle=True` to receive
them as `RawEvent` instead. `SESSION` always surfaces as `SessionStarted`,
even with the default filtering. Frames with no dedicated type map to
`RawEvent`, so no event is ever dropped.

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

The typed vocabulary: `TextDelta` / `ReasoningDelta` stream chunks,
`ToolCallEvent` / `ToolInputStart` / `ToolInputDelta` / `ToolInputEnd` /
`ToolInputError` / `ToolResultEvent` tool frames, `SessionStarted`, `Retry`,
`CompactionEvent`, `ApprovalRequired` / `ApprovalHeartbeat` /
`ApprovalResult`, terminal `Done` / `Error`, fallback `RawEvent`, plus
`TypedAgentEvent` (the union), `LIFECYCLE_EVENTS`, and `map_frame` for
mapping one frame at a time.

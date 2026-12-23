<div align="center">
  <h1>novakit</h1>
  <p>
    <a href="https://github.com/bigrivi/novakit/actions/workflows/ci.yml">
      <img src="https://github.com/bigrivi/novakit/actions/workflows/ci.yml/badge.svg" alt="CI">
    </a>
    <a href="https://pypi.org/project/novakit/">
      <img src="https://img.shields.io/pypi/v/novakit.svg?color=%2334D058&label=pypi%20package" alt="PyPI version">
    </a>
    <a href="https://pypi.org/project/novakit/">
      <img src="https://img.shields.io/pypi/pyversions/novakit.svg?color=%2334D058" alt="Python versions">
    </a>
    <a href="https://github.com/bigrivi/novakit/releases/latest">
      <img src="https://img.shields.io/github/v/release/bigrivi/novakit.svg?color=%2334D058" alt="GitHub release">
    </a>
    <a href="LICENSE">
      <img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="Apache 2.0 license">
    </a>
    <a href="https://bigrivi.github.io/novakit/">
      <img src="https://img.shields.io/badge/docs-github%20pages-blue.svg" alt="Documentation">
    </a>
  </p>
  <p><i>An embeddable Agent kernel for Python — complete runtime, host-owned infrastructure.</i></p>
</div>

`novakit` gives Python applications a complete Agent runtime without coupling
them to a server, desktop, user directory, database, or product-specific policy.
Hosts keep control of persistence, approvals, context management, and tools.

## Why novakit?

- **Standalone by design:** install it with `pip` and run it without Nova, a
  database, or user-directory access.
- **One reliable runtime:** reuse the shared turn loop, streaming events, tool
  execution, and terminal tool-call pairing instead of reimplementing them.
- **Host-owned infrastructure:** inject your own session store, approval manager,
  compactor, checkpoints, and task executors through explicit ports.
- **Portable capabilities:** providers, MCP, compaction, background tasks,
  project instructions, hierarchy, skills, and pricing work outside any single
  host product.

## Installation

Python 3.12 or newer is required.

```bash
pip install novakit
```

For local development:

```bash
git clone git@github.com:bigrivi/novakit.git
cd novakit
uv sync --extra dev
```

## Quickstart

Define your provider explicitly (key and optional endpoint), then run one
request:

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

The default session lives only in the `Agent` instance.

### Offline without a key

No key or network? Replay deterministic turns with `FakerLLMProvider`.
Nothing is written to `HOME`, `NOVA_HOME`, or `~/.nova`, and no database
connection is opened:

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

`examples/02_events_and_streaming.py` continues the offline tour with events
and streaming.

## Examples

Runnable examples covering every public feature area live in
[`examples/`](examples/README.md). With the image dependency installed:

```bash
uv sync --locked --extra dev --extra images
```

`examples/02_*`–`examples/20_*` run offline with no keys or network:

```bash
uv run python examples/02_events_and_streaming.py
```

`examples/01_quickstart.py` is a real-provider quickstart: configure provider
environment variables first (see [`examples/README.md`](examples/README.md)).
It requires network access and is excluded from offline smoke.

## Core concepts

### Agent runtime

`Agent` owns the shared turn loop:

1. Resolve or create a session.
2. Persist the user message.
3. Build provider messages.
4. Consume the model stream.
5. Execute each complete tool call as soon as its arguments finish, while the
   rest of the model stream is still arriving. Independent calls run
   concurrently; tools marked `concurrent_safe=False` run alone.
6. Buffer tool messages, persist the assistant message, then flush the tool
   results in declaration order and repeat until completion, input is required,
   execution stops, or the iteration limit is reached.

Every tool call announced to the caller receives a terminal result, error,
rejection, or cancellation result. Providers that only report calls at stream
end (or batch them in `Done`) still execute every complete call, and results
are emitted live to the caller before persistence.

Hosts can use `InMemoryHierarchy` for live parent/child links and `SPAWN_DEPTH`
for task-local delegation depth; neither performs persistence or global lookups.

### Configuration

The runtime depends on the narrow `CoreConfig` protocol with four fields:
`model`, `provider`, `max_iterations`, `reasoning_effort`. `max_iterations`
caps model turns per request; it defaults to `100` in both config dataclasses,
so it only needs setting when bounding long tool loops.

`AgentConfig` is a concrete superset kept for host compatibility (Nova, the
first host product built on this SDK, still constructs it directly). The full
core/host field table and migration notes live in
[`docs/en/reference/compat.md`](docs/en/reference/compat.md); new hosts can
depend on any `CoreConfig`-shaped object instead:

```python
from dataclasses import dataclass


@dataclass
class MyConfig:
    model: str = "my-model"
    provider: str = "my-provider"
    max_iterations: int = 10
    reasoning_effort: str | None = None
```

This object satisfies `CoreConfig` and can be passed directly to `Agent`. Keep
host-specific settings in your own configuration type rather than adding them to
`AgentConfig`.

### Sessions and persistence

`InMemorySession` is the default. Each instance owns its sessions, messages, and
current-session `ContextVar`.

Implement `SessionProtocol` and inject it through `AgentOptions(session=...)` to
use a database or another persistence backend.

Hosts that need branching can use `novakit.session.fork.fork_session` with a
`SessionForkStore`; it copies whole messages, preserves tool pairing and route
metadata, and never mutates the source session.

### Session titles

`novakit.agent.title.generate_session_title` builds the untrusted-message prompt,
cleans markdown/quote wrappers, enforces the length limit, and applies a one-shot
timeout. It returns `None` on failure and never schedules work or writes a title;
the host decides when to run it and how to persist the result.

```python
from novakit.agent.title import generate_session_title

title = await generate_session_title(
    llm,
    first_message="Investigate the flaky tests",
    model="my-model",
    session_id=session.id,
)
if title is not None:
    await session.apply_generated_title(session.id, title, expected_title)
```

### Project instructions

`novakit.prompt.discover_project_instructions` discovers host-supplied global
instructions and project files from the git root to the workspace, applies
filename precedence, screens project files for high-confidence injection shapes,
and truncates from the broadest end. The host supplies the global directory and
policy through `ProjectInstructionConfig`; novakit never reads `HOME` or
`NOVA_HOME` itself.

```python
from novakit.prompt import ProjectInstructionConfig, discover_project_instructions

instructions = discover_project_instructions(
    workspace,
    ProjectInstructionConfig(global_dir=host_instruction_dir),
)
```

`novakit.prompt` also exposes product-neutral section helpers for ordered
composition, environment rendering, sub-agent rosters, and abbreviated skill
lists. Product persona, delegation policy, and final section order remain with
the host.

### Tools and approvals

Register tools with `ToolRegistry` and the `@tool` decorator. Tool behaviors can
normalize input, authorize execution, post-process results, and run success
hooks. `@tool(..., concurrent_safe=False)` marks a tool that must run without
overlapping other calls; concurrent-safe calls are scheduled together and
non-concurrent-safe calls wait for active tools and block later calls until
they finish. Hosts bound how many calls may execute at once with
`AgentPorts(max_tool_concurrency=...)` (None = unbounded, 1 = fully serial).
Tool messages are persisted after the assistant message in declaration order,
while `TOOL_CALL`/`TOOL_RESULT` frames stream as they occur.

Approvals use a process-local `InMemoryApprovalManager` by default. Subscribe to
`APPROVAL_REQUIRED` and call:

```python
agent.resolve_approval(request_id, approved)
```

Inject a different manager through `AgentPorts(approval=...)` when the host has
its own approval policy.

Loop guardrails classify no tool as read-only by default
(`ToolGuardrails().read_tools` is empty, so repeated identical calls still
halt via `max_same_call`). Pass your own set explicitly:

```python
from novakit.agent import ToolGuardrails

guardrails = ToolGuardrails(read_tools=frozenset({"read", "search"}))
```

A convenient source is the registry's `Tool.read_only` flags. The empty
default is a `0.2` behavior change (previously a frozen historical host
set); undeclared tools also default to `read_only=False`, so mark read
tools explicitly.

`register_direct(..., codemode=True)` registers a host-only tool: hidden from
`get_schema()` (model visibility) but still callable via `get()`/`call()`.
`codemode` is model visibility, not execution authorization.

Tools that declare a `turn_context` parameter also receive
`turn_context.invoke_nested(parent_tool_call_id, tool_call, arguments)`: a
backward-compatible seam that runs one nested tool call through the same
behavior/approval/guardrail/cancel chain with `persist=False`. Nested frames
(`TOOL_CALL`/`TOOL_RESULT`, approvals) stay visible on the parent stream, but
nothing is written to the model session — only the outer tool result enters
model context. It exists for host bridges such as a Code Mode host callback
that must reuse agent policy without polluting the conversation. The nested
DONE frame is consumed for result mapping only and never forwarded, so a
nested turn cannot end the outer turn early. Under run(), nested frames are
additionally yielded inline to stream-only consumers, with the bus emit kept
exactly-once (never re-emitted on yield).

### Host ports

```python
from novakit import AgentOptions
from novakit.agent import AgentPorts

options = AgentOptions(
    session=my_session,
    tools=my_tools,
    events=my_events,
    ports=AgentPorts(
        compactor=my_compactor,
        approval=my_approval_manager,
        begin_turn=my_checkpoint_recorder,
    ),
)
```

- `SessionProtocol` controls persistence.
- `Compactor` controls context compaction and never receives a Nova database type.
- `ApprovalManager` controls tool approval policy.
- `begin_turn` records host-specific checkpoints.
- `poll_inbox` steers a running request: when a turn completes, pending
  `InjectedMessage` items are persisted as `variant="steer"` user messages,
  announced as `STEER` frames, and run as another turn.

Broader stream-end cleanup remains the host server or UI's responsibility;
`novakit` guarantees terminal pairing inside its tool invoker.

### Compaction

`novakit.compaction.DefaultCompactor` provides portable history planning, tool
result snipping, summary generation, retry, and circuit-breaking while satisfying
the existing `Compactor` port. The default in-memory persistence adapter works
with `InMemorySession`:

```python
from novakit import AgentOptions
from novakit.agent import AgentPorts
from novakit.compaction import (
    CompactionConfig,
    DefaultCompactor,
    MemoryCompactionStore,
)
from novakit.session import InMemorySession

session = InMemorySession()
compactor = DefaultCompactor(
    model="my-model",
    provider="my-provider",
    store=MemoryCompactionStore(session),
    config=CompactionConfig(summary_keep_tokens=20_000),
)
options = AgentOptions(
    session=session,
    ports=AgentPorts(compactor=compactor),
)
```

Hosts inject the pieces that depend on their environment:

- `TokenResolver` supplies token estimates and context limits. The default uses
  novakit's built-in model table; hosts with a model catalogue can inject their
  own resolver.
- `ToolOutputSink` optionally stores full tool output before it is snipped.
  novakit calls the sink but never chooses or creates an offload directory.
- `CompactionStore` persists content updates, summaries, compaction markers, and
  timestamps. `MemoryCompactionStore` is the standalone default; database hosts
  provide a thin adapter.

No compaction path reads `HOME`/`NOVA_HOME`, creates user directories, or performs
database I/O unless the host injects code that does.

### Background tasks

`novakit.tasks.BackgroundTaskManager` provides executor registration, separate
foreground/background concurrency pools, per-session quotas, timeouts,
cancellation, progress, listeners, retention, and bounded output. Hosts supply
executors; the manager has no process-global singleton or built-in registry.

```python
from novakit.tasks import BackgroundTaskManager

manager = BackgroundTaskManager(max_concurrent=2)
# Register a host executor that implements kind and execute(...).
record = manager.submit(
    "host_kind",
    {"argument": "value"},
    session_id=session.id,
    label="Host work",
    timeout_seconds=30,
    background=True,
)
completed = await manager.wait(record.task_id, session.id, timeout=5)
```

## Optional runtime utilities

- `novakit.tasks.process.run_process` executes an explicit argv/cwd/environment,
  streams merged output, and kills the process tree on cancellation.
- `novakit.skills` parses and scans `SKILL.md` files under a caller-supplied root
  and provides a case-insensitive catalog.
- `novakit.checkpoints.CheckpointStore` captures and restores file pre-images
  under an explicit root path or root provider. It never chooses a home directory.

## Providers

Included providers:

- OpenAI Chat Completions
- OpenAI Responses
- Anthropic
- Ollama

The package also includes streaming framing, retry policy, image handling,
tokenization, reasoning metadata, and configurable User-Agent support.

`novakit.pricing` provides pure per-million-token cost math and unknown-price
handling. Catalogue loading and model discovery remain host responsibilities.

### Optional MCP support

Install the optional namespace with `pip install novakit[mcp]`. It provides a
JSON-RPC client, stdio/HTTP transports, and deterministic tool-name allocation
without choosing servers, settings, or permissions for the host.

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

## Development

```bash
uv sync --locked --extra dev
uv run pytest -q --cov=novakit --cov-report=term-missing
uv run ruff check novakit tests
uv run ruff format novakit tests
uv run mypy
uv build --wheel --out-dir dist
bash scripts/smoke_wheel.sh
```

The test suite enforces at least 99% line coverage for the `novakit` package.
Coverage runs offline; provider transports, filesystem access, and external
services are replaced with test doubles.

The wheel smoke test installs the built wheel into an isolated directory and
verifies that a default agent can complete an in-memory conversation without
loading Nova.

## Documentation

- [Documentation site](https://bigrivi.github.io/novakit/)
- [Changelog](CHANGELOG.md)
- [Issues](https://github.com/bigrivi/novakit/issues)

## Release process

Tagging `vX.Y.Z` starts `.github/workflows/publish.yml`. It verifies the tag
against both `pyproject.toml` and `novakit/version.py`, runs the full test/lint/type
preflight, checks distribution metadata, builds and smoke-tests sdist/wheel, then
publishes the same artifacts to TestPyPI. An isolated TestPyPI installation must
pass before the protected PyPI environment can publish through OIDC Trusted
Publishing.

Repository administrators must create protected GitHub environments named
`testpypi` and `pypi`, enable required reviewers for manual approval, and register
both environments as trusted publishers on their respective PyPI indexes. The
workflow deliberately has no long-lived API tokens.

## License

Apache-2.0. See [LICENSE](LICENSE).

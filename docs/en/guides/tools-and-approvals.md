# Tools and approvals

Tools are plain functions registered in a `ToolRegistry`. Behaviors customize
execution; approvals gate it.

## Registering tools

Use the `@tool` decorator, then register the function into a registry:

```python
from novakit import ToolRegistry, tool


@tool(name="add", description="Add two numbers.")
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


registry = ToolRegistry()
registry.register(add)
```

`Tool` carries `name`, `description`, `func`, `params_schema`, plus
`read_only`, `concurrent_safe`, and `from_mcp` flags. `ToolRegistry` can also
copy another registry (`ToolRegistry(source=...)`) and resolve MCP-backed
tools by name (`from_mcp`), since per-argument host rules written for
built-in tools do not transfer to an arbitrary server's schema.

`concurrent_safe` is enforced by the turn loop. Complete tool calls are
executed as they arrive from the provider stream: calls with
`concurrent_safe=True` may overlap, while a call with `concurrent_safe=False`
waits for active calls to finish, runs exclusively, and blocks later calls
until it completes. Hosts additionally bound overlap with
`AgentPorts(max_tool_concurrency=...)`: None is unbounded and 1 is fully
serial. Live `TOOL_CALL`/`TOOL_RESULT` frames stream immediately; their
messages are buffered and persisted after the assistant message in
declaration order, keeping assistant-to-tool pairing intact.

Register a host-only tool with `register_direct(..., codemode=True)`: it
stays callable via `get()`/`call()` and survives `ToolRegistry(source=...)`
copies, but `get_schema()` hides it from the model. `codemode` is model
visibility, not execution authorization.

## Authoring tools

Omit `parameters=` and the `@tool` decorator infers the model-facing schema
from type annotations plus the Google-style `Args:` descriptions:

| Annotation | Schema |
| --- | --- |
| `str` / `int` / `float` / `bool` | `string` / `integer` / `number` / `boolean` |
| `list[T]` | `array` with inferred `items` |
| `dict[str, T]` | `object` with inferred `additionalProperties` |
| `X \| None` / `Optional[X]` | inferred schema, nullable |
| `Literal[...]` / `Enum` | `enum` of values |
| `Annotated[T, "note"]` | inferred schema plus `description` |

- Parameters with defaults are optional; the rest are `required`.
- Unannotated parameters are leniently exposed as `{"type": "string"}`.
- `turn_context` and `session_id` are never part of the schema: the runtime
  fills them by parameter name (`session_id` keeps its parameter name, just
  like `turn_context`).
- Explicit `parameters=` always wins, and `register_direct` never infers.
- Unsupported annotations, or annotations that cannot be resolved when
  `from __future__ import annotations` is in effect, raise
  `ToolDefinitionError` (exported from `novakit.tools`) at decoration time,
  so a bad definition fails fast instead of leaking to the model.

`ToolInvoker.execute` validates before the function ever runs:

- Missing required arguments fail with
  `content="Missing required argument(s): <names>"` instead of `TypeError`.
- Unknown model-supplied arguments are ignored for functions without
  `**kwargs` (kept when `**kwargs` is present) instead of raising `TypeError`.

Bound execution time and approvals at registration:

```python
@tool(description="Sleep, then answer.", timeout=0.05)
async def slow() -> str: ...


@tool(description="Deploy the demo app.", requires_approval=True)
def deploy(env: str = "prod") -> str: ...
```

- `timeout=` fails the call with `content="Tool timed out after {timeout}s"`;
  cancellation still propagates and terminal pairing is preserved.
- `requires_approval=True` (also on `register_direct`) binds the generic
  `ApprovalRequiredBehavior` at registration, unless an explicit
  `set_behavior` says otherwise (explicit always wins). Without an approval
  manager the call is refused through the existing no-manager path.

## ToolBehavior

Bind cross-cutting logic per tool with `set_behavior`:

```python
from novakit.tools import DefaultToolBehavior

registry.set_behavior("add", DefaultToolBehavior())
print(registry.behavior_for("add"))
```

`ToolBehavior` is a `Protocol` with hooks to normalize input, authorize
execution, post-process results, and run success hooks. `behavior_for(name)`
returns the bound behavior or a no-op `DefaultToolBehavior`; use
`has_behavior(name)` when you need to distinguish "bound" from "default".

## Approvals

The default is a process-local `InMemoryApprovalManager` with heartbeat,
abort, and session-scoped grants. Subscribe to `APPROVAL_REQUIRED` and resolve
it explicitly:

```python
from novakit.events import AgentEvent


async def on_event(event, payload):
    if event is AgentEvent.APPROVAL_REQUIRED:
        agent.resolve_approval(payload["request_id"], True)
```

Call shape used by hosts:

```python
agent.resolve_approval(request_id, approved)
```

Inject a different policy through the ports seam when the host owns approvals:

```python
from novakit import AgentOptions
from novakit.agent import AgentPorts

options = AgentOptions(ports=AgentPorts(approval=my_approval_manager))
```

`ApprovalManager` and `InMemoryApprovalManager` live in
`novakit/tools/approval.py`; `AgentPorts` in `novakit/agent/ports.py`.

### Programmatic approval handler

For non-interactive hosts, pass `approval_handler` in `AgentOptions` instead
of answering `APPROVAL_REQUIRED` on the stream:

```python
from novakit import AgentOptions
from novakit.agent import ApprovalRequest


async def approve(request: ApprovalRequest) -> bool:
    return request.tool_name != "shell"


options = AgentOptions(approval_handler=approve)
```

The handler runs as a background task after the `APPROVAL_REQUIRED` bus
emit, which still carries the original dict payload unchanged — so it
coexists with UI subscribers. `ApprovalRequest` carries `id`, `tool_call_id`
(`toolCallId`), `tool_name` (`toolName`), `command` (default `""`), and the
original payload in `data` (`to_dict()` returns a copy;
`from_dict()` raises `ValueError` on a missing or empty `id`). The verdict
resolves the pending request: a handler racing a manual `resolve_approval`
settles first-wins (the manager discards answered requests, so the loser is
a no-op), a handler error denies the request (fail-closed), and a cancelled
handler propagates without resolving.

## Terminal pairing and guardrails

Every tool call announced to the caller receives a terminal result, error,
rejection, or cancellation result — guaranteed inside `ToolInvoker`. Loop
guardrails classify no tool as read-only by default:
`ToolGuardrails().read_tools` is empty, so repeated identical calls still
halt via `max_same_call`.
Pass your own set explicitly; a convenient source is the registry's
`Tool.read_only` flags:

```python
from novakit.agent import ToolGuardrails

guardrails = ToolGuardrails(read_tools=frozenset({"read", "search"}))
```

The empty default is a `0.2` behavior change (previously a frozen
historical host set); undeclared tools also default to `read_only=False`,
so mark read tools explicitly.

## Nested tool calls (host bridge)

Tools that declare a `turn_context` parameter receive
`turn_context.invoke_nested(parent_tool_call_id, tool_call, arguments)`. It
runs one nested call through the same behavior/approval/guardrail/cancel chain
via a child `ToolInvoker` with `persist=False`: every nested frame is
forwarded to the parent stream, but nothing is written to the model session.
Only the outer tool result enters model context. The seam is backward
compatible (`ToolContext.invoke_nested` defaults to `None`,
`ToolInvoker(persist=True)` keeps existing ordering) and exists for host
bridges such as a Code Mode host callback. The nested DONE frame is consumed
for result mapping only and never forwarded, so a nested turn cannot end the
outer turn early. Under `run()`, nested frames are additionally yielded
inline to stream-only consumers, with the bus emit kept exactly-once
(never re-emitted on yield).

## API reference

::: novakit.tools.ToolRegistry
::: novakit.tools.tool
::: novakit.tools.ToolDefinitionError
::: novakit.tools.ToolBehavior
::: novakit.tools.DefaultToolBehavior
::: novakit.tools.ApprovalRequiredBehavior
::: novakit.tools.ApprovalManager
::: novakit.tools.ApprovalRequest
::: novakit.tools.InMemoryApprovalManager

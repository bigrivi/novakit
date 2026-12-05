# Agent lifecycle and concurrency

One `Agent` serves one request at a time. Concurrent `chat_stream` calls
on the same instance are not supported: the per-request reset only clears
state at the start of a call, so two overlapping calls would share the
mutable runtime underneath.

## What is instance-level

- `_abort_event` (`asyncio.Event`, created once in `_initialize_runtime`):
  the cancel signal for the running request. `interrupt()` sets it;
  `_start_completion_stream` hands it to the provider stream and
  `ToolInvoker` observes it between tool calls.
- `TurnState` (`self.state`): prompt inputs for the active turn
  (`workspace`, `base_system_prompt`) plus the `overflow_recovered`
  latch. Shared with `AgentSession` and the prompt provider by reference.
- Guardrails (`self._guardrails`, plus `guardrails_factory`): loop
  observations for the active request.

## What happens at the start of each request

`_stream_request` runs three resets before doing any work
(`novakit/agent/core.py`):

```python
self._abort_event.clear()
self._reset_guardrails()
self.state.overflow_recovered = False
```

Semantics:

- `clear()` wipes any previous cancel signal. In particular, an
  `interrupt()` issued while no request is running is swallowed by the
  next request's `clear()` — it does not cancel that request. Only an
  `interrupt()` issued *during* a run stops it (checked in `_run_turn`
  via `_stop_if_aborted`, and by the provider stream / approval wait).
- `_reset_guardrails()` rebuilds (factory) or empties (default)
  observations, so loop detection never leaks across requests.
- `overflow_recovered = False` re-arms the one compact-and-retry per
  request.
- `TurnState.workspace` is overwritten per request by
  `apply_active_workspace` during `_prepare_request`; it is not cleared,
  just replaced.

## Supported patterns

One request per agent (recommended):

```python
agent = Agent(config, llm, options=options)
async for event, payload in agent.chat_stream("Hello"):
    ...
```

or sequential reuse — awaiting each call fully before starting the next:

```python
agent = Agent(config, llm, options=options)
await agent.run("first")
await agent.run("second")  # previous state was reset at start
```

Do not `asyncio.gather` two `chat_stream`/`run` calls on one agent.
For parallel work, construct one `Agent` per concurrent request (they
can share the same `ToolRegistry`, provider, and session store object;
each `Agent` still owns its abort signal, guardrails, and turn state).

Cancelling a running request: call `agent.interrupt()` from another
task while `chat_stream` is iterating. The loop observes the signal at
the next turn boundary, tool boundary, or approval wait, and terminates
with `DONE(reason="stopped")`.

## Relation to `run()` / `Conversation`

`Agent.run(...)` collects the frames of one `chat_stream` request into a
`RunResult`; `conversation()` binds an agent to a session id for
back-and-forth turns. Both are single-flight conveniences over the same
lifecycle — none of them makes concurrent use safe.

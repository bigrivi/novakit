# Run handle design (proposal)

> Proposal — awaiting maintainer approval before implementation.
> No implementation code is written for this proposal.

## Goal

Give each request its own handle so cancellation, guardrails, and turn
state no longer live on the shared `Agent`:

```python
run = agent.start("Hello")          # -> Run, starts immediately
async for event, payload in run:    # frames, same order and shapes as today
    ...
run.cancel()                        # cancel only this request
result = await run.result()         # -> RunResult (reuses the D1 shape)
```

## What moves from `Agent` to `Run`

- Cancel token: a fresh `asyncio.Event` per `start()`, replacing the
  shared `_abort_event` for everything that request does (provider
  stream, `_stop_if_aborted`, approval wait, tool invoker).
- Guardrails: one `ToolGuardrails` per `Run` — built from
  `guardrails_factory` when present, otherwise a per-run copy
  (`copy.deepcopy` of the configured instance or a fresh default).
  No `reset()` sharing across requests.
- Turn state: a fresh `TurnState` per `Run` (`workspace`,
  `overflow_recovered`), threaded into a per-run `AgentSession` view and
  prompt provider instead of `self.state`.

`Agent` keeps the sharable configuration: `config`, `llm`,
`tool_registry`, `events`, `session` store, `compactor`, `approval`
manager, `begin_turn`, ports. `_initialize_runtime` does not change:
it still assigns the shared graph once; `start()` only derives
per-request objects from it.

## `Run` surface

```python
class Run:
    def __init__(...): ...          # internal; use agent.start(...)
    def __aiter__(...) -> ...: ...  # yields AgentEventFrame in today's order
    def cancel(self) -> None: ...   # sets this run's event only
    async def result(self) -> RunResult: ...
```

- `async for` streams exactly the frames `chat_stream` yields today
  (`SESSION`, `START`, `TURN_START`, tool/text frames, `TURN_END`,
  terminal `DONE`/`ERROR`).
- `.cancel()` is the per-run `interrupt()`; it never touches other runs.
- `await run.result()` collects the frames into the existing `RunResult`
  (`text`, `session_id`, `stop_reason`, `usage`, `tool_calls`, `cost`,
  `error`) without duplicating the accumulation logic in `Agent.run`.

`chat_stream` / `run` / `conversation` stay as thin wrappers:
`chat_stream(input, ...) == agent.start(input, ...)` iterated inline,
so the event order and payload contract is unchanged.

## `interrupt()` compatibility path

`interrupt()` keeps working during the transition, mapped onto the
active-run set:

- With no active run: no-op (records nothing; the next `start()` begins
  uncancelled — same as today's swallow-at-`clear()` semantics, made
  explicit).
- With exactly one active run: equivalent to `run.cancel()`.
- With several active runs (only possible once agents are shared across
  tasks): cancels all active runs belonging to this agent. Hosts that
  need selective cancellation must keep their `Run` handles.

The mapping (last-run-only vs all-runs) is the one open detail; the
default proposed is all active runs, since silent partial cancellation
is worse than broad cancellation.

## Migration path

1. Add `Run` + `agent.start(...)` alongside `chat_stream`; no existing
   signature changes.
2. Reimplement `chat_stream`/`run` on top of `start()`; keep frame order
   byte-identical (covered by current runtime tests).
3. Migrate Nova call sites that need selective cancellation to hold
   `Run` handles; `interrupt()` remains for the single-flight case.
4. Only then consider removing the shared `_abort_event` / shared
   `TurnState` — a major-version decision, not part of this proposal.

## Risks

- Event order: the turn loop is untouched, but `SESSION`/`START` emission
  must still happen exactly once per run — the wrapper must not emit and
  then let `Run` emit again.
- Busy state: today, a second `chat_stream` on one agent silently
  interferes; with `Run`, the agent must either support true concurrent
  runs (per-run session cursor required — `InMemorySession`'s task-local
  current session is not enough) or reject a second active run loudly.
  The proposal chooses loud rejection until session cursors are per-run.
- `Conversation`: stays a `(agent, session_id)` pair; `stream()`/`run()`
  on it create one `Run` per turn. Concurrent turns on one
  `Conversation` are rejected the same way.

> Proposal — awaiting maintainer approval before implementation.

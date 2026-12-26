# Changelog

All notable changes to `novakit` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versioning follows
[Semantic Versioning](https://semver.org/).

## [0.2.6] - 2026-12-26

### Changed

- `temperature` is now a core-read per-call contract instead of a host-only
  field: `AgentConfig.temperature`/`CoreAgentConfig.temperature` default to
  `None` (the previously ignored `0.7` default is gone, so the default wire
  behavior is unchanged — no temperature is sent unless one is set). When
  set, the turn loop passes it to `LLMProvider.chat`/`chat_stream` as the
  `temperature` keyword, and each built-in provider writes it into the
  request body after flattening `request_options`, so a per-call pin wins
  over a configured one without mutating the shared provider instance.
  Providers that predate the parameter receive no new keyword when the
  temperature is unset.

## [0.2.5] - 2026-12-23

### Changed

- Streaming tool execution: complete `ToolCall` inputs are dispatched as soon
  as a provider finishes their arguments instead of waiting for the entire
  model response. Independent calls run concurrently and their
  `TOOL_CALL`/`TOOL_RESULT` frames stream immediately; `concurrent_safe=False`
  tools run exclusively, waiting for active calls and blocking later calls.
  Hosts bound overlap with `AgentPorts.max_tool_concurrency` (None =
  unbounded, 1 = fully serial; values below 1 raise `ValueError`).
- Tool message persistence is deferred: live results are buffered and flushed
  in model declaration order after the assistant message, keeping
  assistant-to-tool pairing and history order intact across concurrent calls
  and stream failures/cancellations.
- `TurnStreamReader` yields `TOOL_CALL` frames when a complete call arrives
  (including batched `Done.tool_calls`), deduplicated by call identifier.
- Ollama's stream parser now emits a complete `ToolCall` once on its terminal
  `done` event rather than re-emitting partial calls on every chunk.

### Fixed

- A provider stream failure after tool calls started stops launching new calls,
  cancels in-flight calls, and persists the failed assistant message with the
  announced calls plus terminal tool results.

## [0.2.4] - 2026-12-17

### Changed

- Internal facade split (no public signature or event-order changes):
  `Agent.run` folding moved to `RunCollector` in `novakit.agent.run_result`,
  the `Agent.stream` mapping loop moved to `typed_stream` in
  `novakit.events.typed`, and the turn-loop bodies moved to `TurnRunner` in
  the new `novakit.agent.loop` (plus `MissingProviderError` to the new
  `novakit.agent.errors`; `novakit.agent.core` re-exports it unchanged).
- Internal facade split, batch 2 (no public signature or event-order
  changes): option/request data shapes moved to the new
  `novakit.agent.types`, approval fan-out moved to `ApprovalDispatcher` in
  the new `novakit.agent.approval_dispatch`, and the `from_model` body
  moved to `build_from_model` in the new `novakit.agent.factory`
  (`novakit.agent.core` re-exports the moved names unchanged).
- Internal `ToolInvoker` split (no public signature or event-order changes):
  single-call execution moved to `ToolCallExecutor` in the new
  `novakit.agent.tool_executor`, argument/result helpers and `ToolOutcome`
  moved to the new `novakit.agent.tool_call` (re-exported from
  `novakit.agent.tool_invoker`), the approval wait moved to
  `ToolApprovalGate` in the new `novakit.agent.tool_approval`, and nested
  call forwarding moved to `NestedCallBridge` in the new
  `novakit.agent.nested_calls`.
- Internal `BackgroundTaskManager` split (no public signature or behavior
  changes): task record storage, retention, and snapshot queries moved to
  `TaskStore` in the new `novakit.tasks.store`, and single-task execution
  moved to `TaskRunner` and `ExecutionContext` in the new
  `novakit.tasks.execution`.
- Internal `CheckpointStore` split (no public signature or behavior
  changes): path safety and constants moved to the new
  `novakit.checkpoint_paths`, on-disk meta/entry I/O to
  `novakit.checkpoint_io`, restore to `CheckpointRestorer` in the new
  `novakit.checkpoint_restore`, turn recording and write-tool wrapping to
  `TurnRecorderSession` in the new `novakit.checkpoint_recording`, and
  listing/pruning to `CheckpointCatalog` in the new `novakit.checkpoint_catalog`
  (`novakit.checkpoints` re-exports the helpers unchanged).
- Internal Anthropic provider split (no public signature or wire-format
  changes): SSE stream translation moved to the new
  `novakit.llm.providers.anthropic_stream`, and message/tool formatting moved
  to `AnthropicMessageFormatter` in the new
  `novakit.llm.providers.anthropic_format` (`anthropic` re-exports the parser
  and helpers unchanged).
- Internal OpenAI Responses provider split (no public signature or wire-format
  changes): SSE stream translation and stream-failure reporting moved to the
  new `novakit.llm.providers.openai_responses_stream`, and input formatting /
  output parsing moved to `ResponsesMessageFormatter` in the new
  `novakit.llm.providers.openai_responses_format`.
- Internal OpenAI Chat provider split (no public signature or wire-format
  changes): SSE stream translation moved to the new
  `novakit.llm.providers.openai_chat_stream`, and message formatting moved to
  `ChatMessageFormatter` in the new `novakit.llm.providers.openai_chat_format`.

## [0.2.3] - 2026-12-08

### Fixed

- Steer delivery: `poll_inbox` is now consulted at every step boundary
  (after each model/tool turn), not only when the model would otherwise
  finish. A steer submitted mid-tool-loop lands before the next model call
  instead of waiting for the whole request to complete.

## [0.2.2] - 2026-12-08

### Added

- Steer port: `AgentPorts.poll_inbox: PollInbox | None` (`PollInbox =
  Callable[[str], Awaitable[list[InjectedMessage]]]`, with the frozen
  `InjectedMessage(content, display_text=None, images=None)` in
  `novakit.agent.ports`). When a turn ends with reason `"completed"`, the
  loop polls the inbox before emitting `DONE`; any returned messages are
  persisted as `role="user"` / `variant="steer"` (display text packed with
  `encode_display_text`) and announced as a new `AgentEvent.STEER` frame
  (`{"message_ids", "messages", "count", "text", "display_text"}`), then the
  loop runs another turn. Empty inboxes, non-`"completed"` reasons, a set abort flag,
  and a missing port keep the old single-`DONE` path byte-for-byte; poll
  failures fail open (logged, then the normal `DONE` is emitted).

## [0.2.1] - 2026-12-06

- Release-pipeline fix only (no library code changes): the TestPyPI
  verification step now installs with `--index-strategy unsafe-best-match`
  so uv can select the new version from TestPyPI even though an older
  release exists on PyPI. The 0.2.0 tag was withdrawn before reaching
  PyPI because verification could not resolve it across indexes.

### Added

- Custom providers without environment variables or a global registry:
  `create_provider` and `Agent.from_model` accept a keyword-only
  `providers: Mapping[str, ProviderFactory] | None` mapping custom names
  to factories (the new `ProviderFactory = Callable[..., LLMProvider]`
  alias, exported from `novakit.llm`). Mapping keys are folded like names
  (strip/lowercase plus the `openai-responses` alias) and win over the
  built-ins; the custom path never reads the environment
  (`api_key`/`base_url` reach the factory only when passed explicitly, and
  a factory taking no extra parameters surfaces `TypeError` itself).
  `normalize_provider_name` gains keyword-only `extra` for the same
  accepted-name set (unknown-name errors list custom names when given).
  `Agent.from_model("<name>:<model>", providers={...})` routes custom
  prefixes through the mapping (splitting out `api_key`/`base_url` from
  `provider_options` first, so no `TypeError: multiple values`); with a
  ready `llm=` the prefix only has to match `llm.provider_name`, so a
  custom instance needs no mapping entry. Documented in a new "Custom
  providers / 自定义 Provider" section in both configuration guides.
- `Agent.create(config, llm, **parts)`: explicit-parts classmethod mirroring
  every `AgentOptions` field as a flat keyword (same names and types; no
  `options=` parameter). `system_prompt`/`agent_key` take `None` to mean
  "use the `AgentOptions` default", `missing_session` defaults to `"error"`
  like `AgentOptions`, and construction delegates to `cls(config, llm,
  options=...)`, so subclasses inherit it. Documented alongside
  `__init__`/`from_model` in the bilingual configuration guide with a
  three-entry selection table.
- D9: `LLMProvider` gains a non-abstract class attribute `provider_name`
  (`""` by default; custom providers keep prior behavior). The four built-in
  providers set it (`"openai"`, `"openai-response"` via the shared
  `PROVIDER_TYPE_OPENAI_RESPONSE` constant, `"anthropic"`, `"ollama"`), and
  `Agent` exposes the read-only `effective_provider` (explicit
  `config.provider`, else the LLM's `provider_name`) used by the start-up log
  and `ToolContext.provider`; a set-but-different pair logs one construction
  warning naming both values. Optional `AgentOptions.compaction:
  CompactionConfig | None` shortcut auto-builds a `DefaultCompactor` over the
  in-memory session (mutually exclusive with `ports.compactor`; a
  non-in-memory session without an explicit compactor fails at construction).
- A4: new minimal `CoreAgentConfig` (`model` required, `provider=""` meaning
  "take it from the LLM", `max_iterations=100`, `reasoning_effort=None`)
  satisfying the `CoreConfig` protocol. Exported from `novakit` and
  `novakit.agent`. `AgentConfig` is unchanged.
- D2: new `novakit.llm.create_provider(name, *, api_key=None, base_url=None,
  **options)` (both `openai-responses`/`openai-response` spellings; reads
  only `OPENAI_API_KEY`/`ANTHROPIC_API_KEY`/`OPENAI_BASE_URL`/
  `ANTHROPIC_BASE_URL`/`OLLAMA_BASE_URL` when the matching argument is None;
  unknown names and missing cloud keys raise the new `ProviderConfigError`)
  plus `Agent.from_model` for `"<provider>:<model>"` one-line construction
  (prefix-only, llm-only, and agreeing-prefix paths; conflicts raise
  `ValueError`). `examples/01_quickstart.py` now teaches path 2 with a
  path-1 one-liner in comments.

- D1/D5: one-shot `Agent.run(user_input, session_id=None, price_lookup=None)`
  collecting one request's `chat_stream` frames into a frozen `RunResult`
  (`text`, `session_id`, `stop_reason`, `usage`, `tool_calls`, `cost`,
  `error`) without duplicating the turn loop; `stop_reason` passes `DONE`
  reasons through, maps `max_iterations` with its `ErrorInfo`, and uses
  `"error"` for other failures. Usage sums per-turn `tokens_input` /
  `tokens_output` / `cache_read_tokens` through a per-call stats collector
  (`RunUsage` fields stay `None` when no turn reports them); `cost` is
  estimated with `novakit.pricing.estimate_cost_from_prices` only when a
  `price_lookup` is given. `Agent.conversation(session_id=None)` returns a
  thin `Conversation` wrapper holding only the session id. New
  `examples/21_run_api.py` offline tutorial. Exported from `novakit.agent`
  (`Conversation`, `ErrorInfo`, `RunResult`, `RunUsage`, `ToolCallRecord`).
- D10/D4: `novakit` top level now re-exports `ToolResult` and
  `create_provider` (from `novakit.llm`), `ToolContext` (from
  `novakit.tools`), and `RunResult` with `Conversation` (from
  `novakit.agent`); no provider classes, no `ScriptedProvider` (still
  `novakit.testing` only). New programmatic approval path:
  `AgentOptions.approval_handler`
  (`Callable[[ApprovalRequest], Awaitable[bool]] | None`, trailing field)
  runs as a background task after the `APPROVAL_REQUIRED` bus emit, which
  still carries the original dict payload unchanged. The frozen
  `ApprovalRequest` (in `novakit/tools/approval.py`, also exported from
  `novakit.tools` and `novakit.agent`) carries `id`, `tool_call_id`
  (`toolCallId`), `tool_name` (`toolName`), `command` (default `""`), and
  the original payload in `data` (`from_dict` tolerates missing keys but
  raises `ValueError` on a missing or empty `id`; `to_dict` returns a copy
  of the original payload). Handler verdicts resolve fail-closed (errors
  deny, cancellation propagates unresolved), race manual
  `resolve_approval` first-wins, and coexist with UI subscribers.
  `ToolInvoker` now also fans top-level approval requests out to the bus,
  so `agent.on(APPROVAL_REQUIRED, ...)` observes them; nested approvals
  still emit exactly once.
- D11: opt-in model-facing wiring for skills, tasks, and checkpoints (none
 of it auto-registers; hosts call the factory and register the result).
 `novakit.skills.make_skill_tools(catalog)` builds `list_skills` /
 `load_skill` (`load_skill` is case-insensitive, unknown names fail with
 the available list; registering both makes the default
 `format_available_skills` tool wording true). `novakit.tasks`
 `.make_task_tools(manager)` builds `task_submit` / `task_get` /
 `task_wait` / `task_cancel` taking `session_id` from the injected
 `turn_context` only (outside a live turn they fail with "No session
 context available"); records serialize as trimmed JSON, and the tools
 add no shell or code execution. `CheckpointStore.wrap_write_tool(func)`
 wraps a file-writing function so each call auto-records a pre-image
 (target: `path` / `filePath` / `file_path` kwarg, else first positional
 string; on-disk changes are recorded even when the function raises;
 no-op without an active recorder). `ToolContext` gains a trailing
 `session_id: str = ""` field filled by the runtime, so session-scoped
 tools no longer need a model-visible `session_id` parameter.
- A1: new `novakit.events.typed` submodule (`novakit/events.py` is now the
  `novakit.events` package; `from novakit.events import AgentEvent,
  AgentEventFrame, EventBus, done_payload, error_payload` keeps working
  verbatim) with frozen-dataclass typed views over `chat_stream` frames
  (`TextDelta`, `ReasoningDelta`, `ToolCallEvent`, `ToolResultEvent` holding
  the original `ToolResult` as-is, `ApprovalRequired` keeping the raw
  payload dict with `request=None` when the id is missing or empty,
  `Done`/`Error`, `SessionStarted`, `Retry`, `ToolInputStart/Delta/End/
  Error`, generic `CompactionEvent(event, data)` for the compaction/context
  frames, `ApprovalResult`, `ApprovalHeartbeat`, and `RawEvent`), the
  `TypedAgentEvent` union, the `LIFECYCLE_EVENTS` set, and the pure
  `map_frame(event, data)` mapper (`None` for lifecycle frames, `RawEvent`
  for unmapped frames so no event is dropped). New `Agent.stream(...)`
  mirroring `chat_stream`'s parameters plus `include_lifecycle: bool =
  False`, yielding `TypedAgentEvent` in wire order (`SESSION` always maps
  to `SessionStarted`; lifecycle frames are skipped unless opted in, when
  they surface as `RawEvent`).

- D3 tool authoring: `@tool` infers the model-facing JSON Schema from type
  annotations (`str`/`int`/`float`/`bool`, `list[T]`, `dict[str, T]`,
  `X | None`/`Optional`, `Literal`, `Enum`, `Annotated`) plus Google-style
  `Args:` descriptions when `parameters` is omitted (unannotated parameters
  are exposed as strings; `turn_context`/`session_id` are excluded;
  unsupported or unresolvable annotations raise the new `ToolDefinitionError`
  from `novakit.tools` at decoration time). `ToolInvoker.execute` now checks
  required arguments (`Missing required argument(s): ...`), ignores unknown
  arguments for functions without `**kwargs`, and enforces `Tool.timeout_seconds`
  (`Tool timed out after {timeout}s`); `@tool`/`register_direct` accept
  `timeout` and `requires_approval`, the latter binding the new generic
  `ApprovalRequiredBehavior` unless an explicit `set_behavior` wins. New
  offline `examples/22_tool_authoring.py` and bilingual "Authoring tools" /
  "编写工具" guide sections.
- Bilingual English/Chinese docs with English default and /zh/.
- Backward-compatible nested tool-call seam: `ToolContext.invoke_nested` and
  `ToolInvoker(persist=False)` / `invoke_nested()` reuse the
  behavior/approval/guardrail/cancel chain while keeping nested results out of
  the model session; nested frames stay visible on the parent stream and are
  yielded inline under `run()` with exactly-once bus emit (Code Mode host
  bridge).
- Tutorial-style runnable examples covering all public SDK feature areas, with
  offline CI smoke coverage and a real-provider quickstart.
- `Tool.codemode` visibility seam: `register_direct(..., codemode=True)` hides
  a tool from `get_schema()` while `get()`/`call()`/`list_tools()` keep working
  (model visibility, not execution authorization; preserved by
  `ToolRegistry(source=...)`).
- D6 MCP bridge and child-process environment policy: new
  `novakit.mcp.register_mcp_tools(registry, client, *, server_name,
  prefix=True)` registers every `list_tools` entry with collision-safe
  `allocate` names (honoring pre-existing registry names), `from_mcp=True`,
  and `read_only=False` (a server's side effects are unknown), returning the
  public names; tool failures (`isError`) and `McpError` both surface as
  failed `ToolResult`s. New frozen `novakit.tasks.EnvPolicy`
  (`inherit`/`allow`/`extra`, with `build()`) filters inherited environments
  for `StdioTransport` (`env_policy=` parameter; `create_transport` gains
  `inherit_env`/`env_allow` config keys with explicit `env` still winning)
  and `run_process` (`env_policy=` parameter, `environment=` overriding on
  top); without an explicit policy the 0.2 default applies (minimal `PATH`
  baseline plus explicit `env`/`environment`, no full inheritance — pass
  `EnvPolicy(inherit=True)` / `inherit_env=True` to restore), guarding
  child processes against secret leaks such as API keys.
- Note: the `0.1.0` entry below says `ToolRegistry.from_mcp`, but no such
  method exists; the marker is the `Tool.from_mcp` field (set via
  `register_direct(..., from_mcp=True)`, as the new bridge does).
- Deterministic test doubles: `novakit.testing.ScriptedProvider` replays a
  fixed `Turn` script (`text`/`tool_call`/`tool_calls`/`error`/
  `reasoning_then_text`), one turn per model call, records each request on
  `requests` for assertions, and raises a clear `RuntimeError` when the
  script runs out. `FakerLLMProvider` is unchanged.

### Changed

- `SessionContext.turn_count` and `Session.turn_count` are renamed to
  `user_turn_count` (counting semantics unchanged: user-role messages
  only). The old `turn_count` attribute stays as a deprecated alias
  (getter/setter each emit `DeprecationWarning`; `obj.turn_count += 1`
  keeps working) for one minor release cycle, while keyword construction
  with `turn_count=...` now raises `TypeError`. No `from_dict`/`to_dict`
  mapping exists in novakit, so no stored-key translation was needed.
- 0.2 decision item 1: `Tool.read_only` now defaults to `False` (`@tool`,
  `ToolRegistry.register_direct`, `Tool` field, and the `register()`
  metadata fallback). Undeclared tools are write-assumed; mark read tools
  explicitly with `read_only=True` (fail-closed instead of fail-open).
  `concurrent_safe` still defaults to `True` and is still recorded only.
- 0.2 decision item 2: `ToolGuardrails().read_tools` now defaults to an
  empty set — no tool is auto-classified as read-only. Pass `read_tools`
  explicitly (e.g. derived from `Tool.read_only`); repeated identical calls
  still halt via `max_same_call` regardless.
- 0.2 decision item 3 (B7): `turn_count` now counts user-role messages only
  (`message_count` still counts every message). `InMemorySession.add_message`
  bumps `turn_count` only for `role == "user"`, and `rollback_messages`
  deducts only the deleted user messages. `fork.py` already counted this
  way; the `SessionContext` NOTE is updated to state the semantics.
- 0.2 decision item 4 (B6): `AgentOptions.missing_session` and
  `AgentSessionContext.missing_session` (plus `Agent.create`) now default to
  `"error"`: an unknown explicit `session_id` raises `SessionNotFoundError`
  before anything is created. Pass `missing_session="create"` for the old
  silent-create flow (still logs a `warning`); `session_id=None` is
  unchanged.
- 0.2 decision item 6 (D6): child-process environments no longer inherit the
  parent by default. `EnvPolicy` now defaults to `inherit=False`, building a
  minimal `PATH` baseline (when the parent has one) plus `extra` — `PATH` is
  kept so child command lookup and tool startup keep working.
  `StdioTransport` without an `env_policy` builds the same default plus the
  explicit `env` dict; `create_transport`'s `inherit_env` now defaults to
  `False`; `run_process` without an `env_policy`/`environment` spawns with
  the default policy build instead of inheriting everything. Pass
  `EnvPolicy(inherit=True)` / `inherit_env=True` / `env_allow` to restore.
- 0.2 decision item 8: `novakit/llm/stream_trace.py` now uses the shared
  `PROVIDER_TYPE_OPENAI_RESPONSE` constant (`"openai-response"`, singular)
  instead of the `"openai-responses"` alias in its usage example, so the
  trace label cannot drift from the provider name again.
- D3: tools registered via `@tool` without explicit `parameters` now expose
  an inferred schema (previously empty) whenever the function declares at
  least one non-injected parameter; `register_direct` behavior is unchanged
  (no inference). Explicit `parameters=` keeps working exactly as before.
- A3: `get_registry()` and `ToolRegistry.register_by_metadata()` are
  deprecated (both now emit `DeprecationWarning`; prefer an explicitly
  constructed `ToolRegistry()` with `register()` / `register_direct()`).
  The global `_tool_metadata` table is retained as the `register()`
  fallback. Known downstream caller: Nova's `nova/agent/toolset.py:236`
  uses `register_by_metadata` (warning reaches there by design during the
  notice period).

### Fixed

- B6: `chat_stream(..., session_id="...")` with an unknown id no longer
  silently creates an unrelated session. The new
  `AgentOptions.missing_session` (default `"error"` since 0.2 decision
  item 4, `"create"` opt-in restores the old flow)
  controls the behavior: `"create"` logs a `warning`
  naming the requested id and builds a new session, while `"error"` raises
  the new
  `SessionNotFoundError` (exported from `novakit.session`, message contains
  the id) before anything is created. `session_id=None` is unchanged.
- B1: `DONE` is now emitted on the `EventBus` exactly once per terminal state.
  `_stop_if_aborted` returns the stopped payload without emitting and the
  no-tool completion path in `_run_turn` yields without emitting, so
  `_run_request` is the single `DONE` emit point; stream frame sequences and
  payloads are unchanged (`completed`/`stopped` previously emitted twice).
  `_run_turn` has no production caller besides `_run_request` (verified by
  grep); direct `_run_turn` uses in tests keep the same yielded frames.
- B2: `ToolGuardrails` observations are now scoped to one user request.
  `chat_stream` resets (or rebuilds via the new optional
  `AgentOptions.guardrails_factory: Callable[[], ToolGuardrails] | None`) once
  at the outermost layer, outside the overflow-compaction retry loop inside
  `_run_request`, so retries keep accumulating within the request while
  independent requests no longer accumulate toward `HALT`. `_calls` is a
  `deque` trimmed to the decision window
  (`max(max_same_call, max_no_write_reads) + 1`), `_last_write_index` is
  adjusted on trim with identical decisions, and `_hash_args` uses `sha256`
  (still truncated to 16 chars). Thresholds are unchanged; the default
  `read_tools` is empty since 0.2 decision item 2.
- B12: `chat_stream` now raises the new `MissingProviderError` (a
  `RuntimeError` subclass, exported from `novakit.agent`) at the very start
  when no LLM provider is configured, before any session is created or user
  message is written; the message keeps the `"Agent has no LLM provider"`
  prefix so legacy `except RuntimeError` handlers keep working. Inner
  checks in `_run_request`/`_start_completion_stream`/`_invoke_tools` raise
  the same type; `compact_now` and the `llm=None`-accepting constructor are
  unchanged.
- B4: `_start_request` now awaits `begin_turn` when it returns an awaitable
  (`inspect.isawaitable`), so `async def` hooks actually execute; `BeginTurn`
  is typed `Callable[..., object | Awaitable[object]]`. Hook errors still
  propagate as before.
- B14: bounded the `curl|wget|fetch --data` exfiltration rule to a 200-char
  window (was unbounded `.*` plus lookahead with cubic backtracking) and
  capped threat-scan input at `MAX_SCAN_CHARS` (256 KiB) overall /
  `MAX_LINE_CHARS` (2000) per line with `debug` logging; adversarial inputs
  (`"curl --data " * 5000`, `"curl " * 50000`, `"a" * 1_000_000`) now scan in
  milliseconds.
- B13: `CheckpointStore` validates session/checkpoint identifiers as single
  path segments and confines resolved directories inside the store root.
  Destructive methods raise `ValueError` on unsafe ids, read-only methods
  return empty results, and `begin_turn` returns `None` with a warning.
- B11: tool arguments and result previews now log at `DEBUG` (truncated to
  200 chars); `INFO` keeps only the tool name, elapsed time, and success flag.
  The guardrail-halt warning logs a truncated argument excerpt.
- B16: `BackgroundTaskManager.submit` raises `RuntimeError` when called
  without a running event loop before touching any internal state, and rolls
  back the task record and completion event if task creation fails.
- B15: `run_process` decodes child output with an incremental UTF-8 decoder
  (flushed with `final=True` at EOF and on cancellation) instead of decoding
  each 8 KiB chunk independently, so multibyte characters are never split
  into replacement characters.
- B17: skill frontmatter now parses `>`/`|` block scalars (including `>-`/
  `|-`) and indented plain multiline values without PyYAML, still only
  reading `name`/`description`/`compatibility`/`allowed-tools`;
  `scan_skills_dir` keeps its return type/order but logs a `warning` with the
  directory path and reason for parse failures and duplicates (both kept and
  dropped paths), and new `scan_skills_report()` returns a
  `SkillScanReport(summaries, issues)` with structured `SkillScanIssue`
  records.
- B18: `format_available_skills` accepts keyword-only `list_tool`/
  `load_tool` (default `"list_skills"`/`"load_skill"`, output unchanged);
  passing `None` omits the corresponding hint sentence so hosts without those
  tools stop advertising calls the model cannot make.
- B3: `ToolInvoker.execute` now runs sync tools via `asyncio.to_thread` and
  normalizes return values (`ToolResult` as-is; `str` as content;
  `dict`/`list` as JSON; `None` as empty content; anything else via `str()`),
  so sync functions and non-`ToolResult` returns no longer leak
  `await`/`content` internals to the model; failures keep the
  `"Tool error: "` prefix and now also fill the `error` field.
  `CancelledError` still propagates; `ToolRegistry.call` is unchanged.
- B5: `@tool` and `ToolRegistry.register_direct` accept `read_only`
  (default `False` since 0.2 decision item 1) and `concurrent_safe`
  (default `True`, semantics unchanged) and record
  them on `Tool`; the decorator also stamps metadata on the function as
  `__novakit_tool__`, which `register()` prefers over the global
  `_tool_metadata` table (so `@tool(name="x")` on a differently-named
  function resolves), while `register_by_metadata` keeps working.
  Registering a function with neither description nor schema logs a warning
  (still registers), as does overwriting a global-table name with a
  different function. `concurrent_safe` is recorded only and does not
  affect scheduling yet (S1 future item).
- B8: MCP client/transport robustness (6 items): stdio peer exit (EOF)
  now fails all pending requests with `ConnectionError` (transport-level,
  matching the existing `RuntimeError`-for-transport / `McpError`-for-protocol
  split) and later requests raise immediately; `close()` also fails pending
  requests instead of leaving them to time out. New `McpClient.call_tool_result`
  returns a `ToolCallResult(content, is_error, text)` dataclass;
  `call_tool -> str` behavior is unchanged (still returns text even when
  `isError` is set; docstring now says so). `list_tools` follows `nextCursor`
  pages until exhausted. Inbound server requests (`method` + `id`) are
  answered: `ping` with `{}` result, anything else with `-32601`; reply
  failures are dropped with a debug log. `StdioTransport` gains a `timeout`
  parameter (same name/default `120` as `HttpTransport.timeout`) used for
  `send_request`, wired through `create_transport({"command": ...,
  "timeout": ...})` with no config keys removed. Response/request id matching
  uses `is not None` so numeric id `0` works.
- B9: fixed three provider parser defects (strict-xfail regressions now
  pass): the Ollama stream parser no longer raises `UnboundLocalError` when
  a later chunk arrives after corrupt stored arguments (stored state falls
  back to `{}` and merges); the OpenAI Responses stream parser now creates
  the tool-call entry from a done-only `function_call` item (id from
  `call_id`/`id`), so no `KeyError` is raised; non-stream Responses
  `function_call` items without `arguments` now default to `"{}"` instead
  of serializing `None` as `"null"`.
- B10: removed the implicit tiktoken network dependency from the tokenizer
  tests (fake encoders via monkeypatch, so they run offline);
  `_estimate_with_tiktoken` now logs failures with `log.debug(...
  exc_info=True)` instead of staying silent; the "Unknown context window"
  warning no longer points at a nonexistent Nova `config.json` path and
  instead directs hosts to inject a custom `TokenResolver` or set the new
  `CompactionConfig.context_window_override` (default `None`, wired into
  `get_context_limit`/`evaluate_compaction`/`compact`/`DefaultCompactor`,
  so known-model behavior is unchanged).
- B19 (4 items): `CheckpointStore` gains `clear_current_recorder()`
  (token-aware; hosts should call it at turn end; `begin_turn` still
  overwrites outright and `record_write` without a recorder stays a silent
  no-op); checkpoint post-hashes normalize CRLF to LF on both write and
  `_still_matches`, so a Windows text-mode write no longer counts as
  changed-since (other byte changes still do); `is_context_overflow`
  accepts keyword-only `extra_patterns`/`extra_non_overflow_patterns` for
  localized provider messages (built-in English tuples unchanged;
  `OVERFLOW_PATTERNS` stays a tuple); new `terminate_process_tree()`
  (SIGTERM to the group, taskkill without `/F` on Windows) with
  `kill_process_tree` SIGKILL semantics unchanged, and `run_process`
  cancellation now does terminate → `grace_seconds` (default `2.0`) →
  SIGKILL → 1 s wait, so the extra wait is bounded by
  `grace_seconds + 1`. B7: `SessionContext` counter docstring now records
  that `InMemorySession`/mainstream hosts count `message_count`/`turn_count`
  per message while `fork.py` derives `turn_count` from user messages
  (known inconsistency, behavior unchanged).
- D9: the `effective_provider` mismatch warning no longer misfires on Nova's
  provider vocabulary: the comparison folds case/whitespace and the host
  aliases `openai-compatible` → `openai` and `openai-responses` →
  `openai-response` before comparing, so `provider="openai-compatible"`
  with `OpenAIProvider` (and `openai-responses` with
  `OpenAIResponsesProvider`) stays quiet. `effective_provider` still
  returns the explicit `config.provider` value verbatim, and genuine
  mismatches (e.g. `anthropic` + `OpenAIProvider`) still warn exactly
  once. The alias map lives in `novakit.agent.core` (not the LLM
  factory) so `create_provider` accepts no new names.

## [0.1.0] - 2026-11-26

### Added

- Standalone repository scaffolding, CI, wheel smoke test, and handoff documentation.
- `CoreConfig` protocol for the narrow runtime configuration surface.
- `InMemoryApprovalManager` with heartbeat, abort, and session-scoped grants.
- `InMemorySession` for default per-agent memory persistence.
- `Agent`, `ToolInvoker`, streaming events, tool behaviors, and LLM providers.
- Host ports for session persistence, compaction, approvals, and checkpoints.
- Expanded public API docstrings for events, sessions, tools, providers, and
  runtime protocols.
- `pytest-cov` development dependency and a 99% line-coverage CI gate.
- Offline regression suite expanded to 1024 passing tests and 3 strict xfails for
  known provider edge-case defects, with 99.43% line coverage.
- Portable compaction planning, safe splitting, tool-result snipping, summary
  generation/retry, circuit breaking, and a default `Compactor` implementation.
- Explicit `CompactionConfig`, `TokenResolver`, `ToolOutputSink`, and
  `CompactionStore` injection, plus `MemoryCompactionStore` for standalone use.
- Portable session-title prompts, message construction, cleanup, length limits,
  one-shot generation, timeout injection, and failure handling.
- Portable `novakit.tasks` runtime with executor contracts, concurrency pools,
  quotas, timeouts, cancellation, listeners, retention, and bounded output.
- Optional `novakit[mcp]` module with JSON-RPC client, stdio/HTTP transports,
  injectable client identity, and deterministic tool-name allocation.
- Portable project-instruction discovery, precedence/merge/truncation, and
  configurable untrusted-text threat screening.
- Portable in-memory agent hierarchy and task-local spawn-depth tracking.
- Portable session-fork validation/copy algorithm behind `SessionForkStore`.
- Product-neutral prompt section composition, environment, roster, and skill
  formatting helpers.
- Pure per-million-token pricing math with unknown-price semantics.
- Portable child-process execution with merged output, cancellation, and
  cross-platform process-tree termination through `novakit.tasks.process`.
- Portable skill models, `SKILL.md` scanning, path validation, and case-insensitive
  catalog through `novakit.skills`.
- Portable file checkpoint capture/restore through `novakit.checkpoints`, with an
  explicit root path or root provider and no user-directory default.
- Tagged release workflow with build/publish separation, TestPyPI-before-PyPI
  promotion, protected environments, OIDC Trusted Publishing, version checks,
  release preflight, and isolated TestPyPI install smoke.

### Changed

- The core runtime depends only on `CoreConfig`; `AgentConfig` remains a
  backward-compatible superset for Nova consumers.
- Configuration ownership decided (option A): `AgentConfig` keeps its 11-field
  order frozen in `0.x` for host compatibility; the standalone core reads only
  the four `CoreConfig` fields and ignores the rest. New host fields must not
  be added to `AgentConfig`; removing or reordering fields is a major change.
- `ToolGuardrails` default `read_tools` keeps the historical host tool names
  for compatibility (frozen in `0.x`); hosts should pass `read_tools`
  explicitly, e.g. derived from `Tool.read_only`.
- `ToolRegistry.from_mcp` comments reworded to neutral host phrasing; no
  behavior change.
- Docs: README gains a core/host field table, a `CoreConfig`-shaped host
  config example, and a `ToolGuardrails(read_tools=...)` example.
- Tests: positional `AgentConfig` order lock plus a core-ignores-host-fields
  runtime test.

# Compatibility surface

This page is the 0.2 migration plan. Nothing is removed in this round:
every item below keeps working exactly as today. Each entry names its symbol
location, why it is kept, and the 0.2 plan (remove, migrate, or keep
observing).

See also the [Agent reference](agent.md) for the live API signatures.

## `AgentConfig` — host compatibility superset

Location: `novakit/agent/config.py`.

`AgentConfig` keeps 11 fields in frozen order
(`model`, `provider`, `max_iterations`, `max_tokens`, `temperature`,
`tools`, `memory_review_interval`, `reasoning_effort`, `shell_review`,
`permission_mode`, `shell_read_only`). Only the four `CoreConfig` fields
(`model`, `provider`, `max_iterations`, `reasoning_effort`) are read by the
turn loop; the rest are host compatibility fields the core ignores
(`CoreAgentConfig` is the minimal alternative with no host fields).

Why kept: Nova subclasses and constructs keep working without edits.

0.2 plan: keep observing. Do not add host fields here; removing or
reordering fields is a major change.

## `chat_stream` request parameters (`workspace_dir` et al.)

Location: `novakit/agent/core.py` — `Agent.chat_stream(...)`,
`ChatOptions`, `AgentSession.resolve_session(...)`.

Per-request inputs (`attachments`, `workspace_dir`, `project_id`,
`message_variant`, `display_text`, `regenerate`) stay on the method
signature; `workspace_dir` is only remembered on the session/state, never
used to create directories.

Why kept: Nova passes these per call; the parameter order is part of the
`chat_stream` contract.

0.2 plan: keep. `workspace_dir` semantics (metadata only, no I/O) are
frozen.

## `BackgroundHooks` — three host hook methods

Location: `novakit/agent/session.py` (`BackgroundHooks` Protocol),
no-op default in `novakit/agent/services.py` (`NoopBackground`).

- `maybe_schedule_title_generation(session, first_message)`
- `maybe_schedule_memory_review(turn_count)`
- `schedule_request_learning(tool_call_count, messages_before)` (async)

Why kept: Nova injects title/memory/learning scheduling through these;
the standalone default schedules nothing.

0.2 plan: keep. Method names and call sites (`resolve_session`,
`_run_request`) are frozen.

## `ApprovalManager.pre_request` parameters

Location: `novakit/tools/approval.py`
(`ApprovalManager` Protocol, `InMemoryApprovalManager`).

`pre_request(command, description="", session_id="", rule="", family="",
digest="", tool_name="", target="", dangerous=False)` keeps the full
Nova-era parameter list so remembered-grant lookups
(`rule`/`family`/`digest`/`session_id`) and call-site keyword arguments
keep working. `Behavior` calls it with keywords (`command`,
`description`, `session_id`, `rule`, `family`, `tool_name`;
`novakit/tools/behavior.py`).

Why kept: Nova's approval manager implements this Protocol structurally;
renaming or dropping parameters breaks the host.

0.2 plan: keep observing. New hosts need only `command` plus the grant
keys they use.

## `AgentSessionContext.storage`

Location: `novakit/agent/session.py` (`AgentSessionContext.storage:
SessionRouteStorage | None = None`).

Optional route-recall store behind `record_session_route()`; `None`
(default) means "do not persist the model route".

Why kept: Nova injects its session store here; the trailing default keeps
positional construction working.

0.2 plan: keep.

## `AgentSession._turn_cost`

Location: `novakit/agent/session.py`.

Always returns `None` in the standalone runtime (no pricing catalogue is
configured); per-message `cost` is persisted as `None` while per-run cost
estimation lives in `Agent.run(..., price_lookup=...)`.

Why kept: Nova overrides this hook with its catalogue-backed pricing.

0.2 plan: migrate. The 0.2 direction is one explicit pricing path
(`price_lookup`); `_turn_cost` stays until the host override is moved.

## `ToolGuardrails` default `read_tools`

Location: `novakit/agent/tool_guardrails.py`.

Since 0.2 the default is empty (`ToolGuardrails().read_tools ==
frozenset()`): no tool is auto-classified as read-only, so hosts must pass
`read_tools` explicitly (e.g. derived from `Tool.read_only`). Repeated
identical calls still halt via `max_same_call` regardless.

Why changed (0.2, approved): the historical host-name default silently
shaped loop WARN behavior for hosts that never opted in; an empty default
fails closed and matches the `Tool.read_only=False` default for undeclared
tools.

## `InMemorySession.update_message_content` — "like Nova" docstring

Location: `novakit/session/memory.py`.

The method exists (`update_message_content(message_id, content) -> bool`)
and mirrors the new content into `message.data`, matching the historical
host behavior. The docstring phrase "like Nova" names the host.

Why kept (method): compaction trimming (`DefaultCompactor`) depends on it.

0.2 plan: migrate the wording, not the method. Rephrase the docstring in
host-neutral terms ("mirroring it into `data` for display consistency");
behavior is frozen.

## `tasks/manager.py` — `shell` / `code_run` docstring reference

Location: `novakit/tasks/manager.py` (`resolve_foreground_wait` docstring:
"Shared by the shell and code_run tools...").

`shell` and `code_run` are host tools; novakit owns no such tools
(`novakit/tasks/tools.py` explicitly provides no shell or code
execution). The reference describes who shares the helper, not what
novakit ships.

Why kept (for now): it documents the real caller pair during extraction.

0.2 plan: migrate the wording. Rephrase to "Shared by host foreground
command tools..." without naming Nova tools; behavior is frozen.

## `SessionContext.turn_count` / `Session.turn_count` rename

Location: `novakit/session/models.py`.

Renamed to `user_turn_count` (counting semantics unchanged: user-role
messages only). The old `turn_count` attribute remains as a deprecated
alias on both classes (getter and setter each emit `DeprecationWarning`;
`obj.turn_count += 1` keeps counting) for one minor release cycle, but
keyword construction with `turn_count=...` now raises `TypeError`.
There is no `from_dict`/`to_dict` mapping in novakit, so no stored-key
translation was needed here.

Why kept (alias): hosts read the counter off session objects; the alias
keeps those reads working while they migrate.

0.2 plan: migrate. New code uses `user_turn_count`; alias removal will
be announced again before 0.3.

## `PromptEnvironment` and skill-list formatting

Location: `novakit/prompt/composition.py`.

- `PromptEnvironment(date, home, workspace, platform, shell)` with
  `.render()` — reusable environment section, no product persona.
- `format_available_skills(skills, *, list_tool="list_skills",
  load_tool="load_skill")` — keyword-only tool-name overrides so hosts
  without those tools pass `None` instead of advertising tools that do
  not exist.
- `format_subagent_roster`, `join_sections`,
  `render_project_instructions` — same file, same rationale.

Why kept: Nova's prompt builder delegates to exactly these mechanics;
defaults keep the out-of-box prompt text true.

0.2 plan: keep. The `list_tool`/`load_tool` keyword-only form is frozen.

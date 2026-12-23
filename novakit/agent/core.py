"""Standalone in-memory agent runtime usable by hosts through adapters."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Mapping,
    Sequence,
)
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

from novakit.agent.approval_dispatch import ApprovalDispatcher
from novakit.agent.config import AgentConfig, CoreConfig
from novakit.agent.errors import MissingProviderError
from novakit.agent.factory import build_from_model
from novakit.agent.loop import TurnRunner, repair_tool_arguments
from novakit.agent.ports import AgentPorts
from novakit.agent.run_result import (
    Conversation,
    ErrorInfo,
    RunCollector,
    RunResult,
    RunUsage,
    ToolCallRecord,
    _RunStats,
)
from novakit.agent.services import NoopBackground, StaticPromptProvider
from novakit.agent.session import AgentSession, AgentSessionContext
from novakit.agent.state import TurnState
from novakit.agent.tool_guardrails import ToolGuardrails
from novakit.agent.types import (
    AgentOptions,
    AgentRuntimeDependencies,
    ChatOptions,
    PreparedRequest,
    _noop_begin_turn,
)
from novakit.agent.types import (
    _Messaging as _Messaging,
)
from novakit.compaction.config import CompactionConfig
from novakit.events import AgentEvent, AgentEventFrame, EventBus
from novakit.events.typed import TypedAgentEvent, typed_stream
from novakit.llm import LLMProvider
from novakit.session import InMemorySession
from novakit.session.protocol import SessionProtocol
from novakit.tools.approval import (
    ApprovalRequest,
    InMemoryApprovalManager,
)
from novakit.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from novakit.llm import ChatStreamEvent
    from novakit.llm.factory import ProviderFactory

log = logging.getLogger(__name__)


#: Host vocabulary folded only for the mismatch comparison below. Kept local
#: to this module (not in ``novakit.llm.factory``) on purpose: the factory's
#: ``normalize_provider_name`` raises ``ProviderConfigError`` on unknown
#: names such as ``"openai-compatible"`` or ``"custom"``, while this
#: comparison must never raise and must not widen what ``create_provider``
#: accepts. ``"openai-responses"`` duplicates the factory's
#: ``PROVIDER_ALIASES`` entry so both spellings stay quiet here too.
_EFFECTIVE_PROVIDER_ALIASES: dict[str, str] = {
    "openai-compatible": "openai",
    "openai-responses": "openai-response",
}


def _canonical_provider_key(value: str) -> str:
    """Fold *value* for provider-mismatch comparison (never raises)."""
    key = (value or "").strip().lower()
    return _EFFECTIVE_PROVIDER_ALIASES.get(key, key)


def _resolve_effective_provider(
    config: CoreConfig, llm: LLMProvider | None, *, warn: bool = True
) -> str:
    """Return the provider key routing, logging, and tool context should use.

    The explicit ``config.provider`` wins when set; otherwise the LLM
    provider's ``provider_name`` is used (``""`` when there is no provider
    or it names nothing). A set-but-different pair logs exactly one warning
    naming both values and keeps the explicit config value. Comparison
    folds case/whitespace and the ``openai-compatible``/``openai-responses``
    host aliases, so those spellings stay quiet.

    Args:
        config: Runtime configuration carrying the explicit provider key.
        llm: Active provider, if any.
        warn: Log the mismatch warning; ``False`` for pre-passes that must
            not warn twice (the state-assigning call warns).

    Returns:
        The effective provider key, possibly ``""``.
    """
    configured = config.provider or ""
    claimed = getattr(llm, "provider_name", "") or "" if llm is not None else ""
    if (
        warn
        and configured
        and claimed
        and _canonical_provider_key(configured) != _canonical_provider_key(claimed)
    ):
        log.warning(
            "Agent config provider %r differs from LLM provider_name %r; "
            "using the explicit config value",
            configured,
            claimed,
        )
    return configured or claimed


class Agent:
    """Run model/tool turns against an injected or in-memory session."""

    def __init__(
        self,
        config: CoreConfig,
        llm: LLMProvider | None,
        *,
        options: AgentOptions | None = None,
    ) -> None:
        """Construct an agent without I/O or global lookups.

        Args:
            config: Runtime configuration.
            llm: Completion provider; a turn fails clearly when omitted.
            options: Optional session, tools, events, prompt, and host ports.
        """
        resolved = options or AgentOptions()
        ports = resolved.ports or AgentPorts()
        session = resolved.session or InMemorySession()
        if resolved.compaction is not None:
            if ports.compactor is not None:
                raise ValueError(
                    "AgentOptions.compaction and ports.compactor are mutually "
                    "exclusive; pass only one"
                )
            if not isinstance(session, InMemorySession):
                raise ValueError(
                    "AgentOptions.compaction with a non-in-memory session "
                    "needs an explicit compactor (需要显式 compactor): "
                    "pass ports.compactor instead"
                )
            # Local imports: DefaultCompactor pulls the summary pipeline,
            # which core turns never need unless this shortcut is used.
            from novakit.compaction.compactor import DefaultCompactor
            from novakit.compaction.store import MemoryCompactionStore

            ports = replace(
                ports,
                compactor=DefaultCompactor(
                    model=config.model,
                    provider=_resolve_effective_provider(config, llm, warn=False),
                    store=MemoryCompactionStore(session),
                    config=resolved.compaction,
                ),
            )
        state = TurnState()
        background_tasks: set[asyncio.Task] = set()
        background = NoopBackground()
        messaging = StaticPromptProvider(resolved.system_prompt, state, session)
        session_service = AgentSession(
            AgentSessionContext(
                session=session,
                config=config,
                compaction=ports.compactor,
                agent_key=resolved.agent_key,
                missing_session=resolved.missing_session,
            ),
            state,
            background,
        )
        self._initialize_runtime(
            AgentRuntimeDependencies(
                config=config,
                llm=llm,
                session=session,
                tool_registry=resolved.tools or ToolRegistry(),
                events=resolved.events or EventBus(),
                agent_key=resolved.agent_key,
                is_sub_agent=resolved.is_sub_agent,
                allowed_tools=resolved.allowed_tools,
                state=state,
                background_tasks=background_tasks,
                messaging=messaging,
                background=background,
                session_service=session_service,
                compactor=ports.compactor,
                approval=ports.approval or InMemoryApprovalManager(),
                guardrails=resolved.guardrails or ToolGuardrails(),
                guardrails_factory=resolved.guardrails_factory,
                begin_turn=ports.begin_turn or _noop_begin_turn,
                approval_handler=resolved.approval_handler,
                poll_inbox=ports.poll_inbox,
                max_tool_concurrency=ports.max_tool_concurrency,
            ),
            parent_agent=resolved.parent_agent,
            depth=resolved.depth,
        )

    def _initialize_runtime(
        self,
        dependencies: AgentRuntimeDependencies,
        *,
        parent_agent: Agent | None,
        depth: int,
    ) -> None:
        """Assign all runtime state from one fully assembled dependency graph.

        Args:
            dependencies: Services and objects prepared by the composition root.
            parent_agent: In-memory parent used by hierarchy lookups.
            depth: Delegation depth for spawn limits.

        Raises:
            ValueError: When ``max_tool_concurrency`` is set below 1.
        """
        if (
            dependencies.max_tool_concurrency is not None
            and dependencies.max_tool_concurrency < 1
        ):
            raise ValueError("max_tool_concurrency must be at least 1 or None")
        self.config = dependencies.config
        self.agent_key = dependencies.agent_key
        self.llm = dependencies.llm
        self._effective_provider = _resolve_effective_provider(
            dependencies.config, dependencies.llm
        )
        self.session = dependencies.session
        self.tool_registry = dependencies.tool_registry
        self._events = dependencies.events
        self.parent_agent = parent_agent
        self.is_sub_agent = dependencies.is_sub_agent
        self.depth = depth
        self.allowed_tools = dependencies.allowed_tools
        self.state = dependencies.state
        self._background_tasks = dependencies.background_tasks
        self.messaging = dependencies.messaging
        self.background = dependencies.background
        self.session_service = dependencies.session_service
        self._compactor = dependencies.compactor
        self._approval = dependencies.approval
        self._guardrails = dependencies.guardrails
        self._guardrails_factory = dependencies.guardrails_factory
        self._begin_turn = dependencies.begin_turn
        self._approval_handler = dependencies.approval_handler
        self._poll_inbox = dependencies.poll_inbox
        self._max_tool_concurrency = dependencies.max_tool_concurrency
        self._dispatcher = ApprovalDispatcher(events=dependencies.events)
        # Live view: the dispatcher owns task lifetime; this alias keeps
        # historical reads of the task set (tests, host introspection) working.
        self._approval_tasks = self._dispatcher._approval_tasks
        self._abort_event = asyncio.Event()
        self._runner = TurnRunner(self)

    @property
    def effective_provider(self) -> str:
        """Provider key actually used for routing, logs, and tool context.

        The explicit ``config.provider`` when set, otherwise the LLM
        provider's ``provider_name`` (``""`` when neither names one). A
        set-but-different pair logs one warning at construction naming both
        values and keeps the explicit config value.
        """
        return self._effective_provider

    @classmethod
    def from_model(
        cls,
        model: str,
        *,
        llm: LLMProvider | None = None,
        provider_options: dict[str, Any] | None = None,
        providers: Mapping[str, ProviderFactory] | None = None,
        tools: ToolRegistry | Sequence[Callable[..., Any]] | None = None,
        system_prompt: str | None = None,
        max_iterations: int = 100,
        options: AgentOptions | None = None,
    ) -> Agent:
        """Build an agent from a ``"<provider>:<model>"`` string.

        The model id is everything after the first ``":"``; it may contain
        ``"/"`` but not ``":"`` (e.g. ``"ollama:llama3.1"``,
        ``"anthropic:claude-sonnet-4-5"``). Both Responses spellings
        (``openai-responses``/``openai-response``) map to the same provider.
        A custom ``"<name>:<model>"`` prefix works when *providers* maps
        that name to a factory:

        ```python
        agent = Agent.from_model(
            "custom:my-model", providers={"custom": MyProvider}
        )
        ```

        Args:
            model: ``"<provider>:<model>"`` or a bare model id when ``llm``
                is given.
            llm: Ready provider; skips :func:`create_provider` entirely, so
                no environment is read.
            provider_options: Keyword arguments forwarded to
                :func:`create_provider <novakit.llm.factory.create_provider>`
                (credentials, base URL, timeouts); mutually exclusive with
                ``llm``.
            providers: Custom name-to-factory mapping forwarded to
                :func:`create_provider`; a mapped name wins over the
                built-ins and never reads the environment. A ready ``llm``
                whose ``provider_name`` names a custom provider needs no
                entry here — the prefix only has to match it.
            tools: A :class:`ToolRegistry` used as-is, or a sequence of
                ``@tool``-decorated functions registered into a fresh
                registry (duplicate names fail).
            system_prompt: Convenience prompt; mutually exclusive with
                ``options.system_prompt`` when both are non-empty.
            max_iterations: Turn-loop cap recorded on the config.
            options: Base :class:`AgentOptions`; ``system_prompt`` and
                ``tools`` merge per the rules above, the rest passes through.

        Returns:
            A constructed agent; synchronous, no network requests.

        Raises:
            ValueError: When the prefix is unknown (via
                :class:`ProviderConfigError
                <novakit.llm.factory.ProviderConfigError>`), when neither a
                prefix nor ``llm`` is given, when the prefix disagrees with
                ``llm.provider_name``, or when mutually exclusive arguments
                are combined.
        """
        return build_from_model(
            cls,
            model,
            llm=llm,
            provider_options=provider_options,
            providers=providers,
            tools=tools,
            system_prompt=system_prompt,
            max_iterations=max_iterations,
            options=options,
        )

    @classmethod
    def create(
        cls,
        config: CoreConfig,
        llm: LLMProvider | None,
        *,
        session: SessionProtocol | None = None,
        tools: ToolRegistry | None = None,
        events: EventBus | None = None,
        system_prompt: str | None = None,
        agent_key: str | None = None,
        parent_agent: Agent | None = None,
        is_sub_agent: bool = False,
        depth: int = 0,
        allowed_tools: frozenset[str] | None = None,
        guardrails: ToolGuardrails | None = None,
        guardrails_factory: Callable[[], ToolGuardrails] | None = None,
        ports: AgentPorts | None = None,
        missing_session: Literal["create", "error"] = "error",
        compaction: CompactionConfig | None = None,
        approval_handler: Callable[[ApprovalRequest], Awaitable[bool]] | None = None,
    ) -> Agent:
        """Assemble an agent from explicit parts, mirroring AgentOptions fields.

        This is the explicit-parts entry: every keyword maps one-to-one onto
        the same-named :class:`AgentOptions` field. Users who already hold a
        full ``AgentOptions`` should keep ``Agent(config, llm,
        options=...)``; users starting from a ``"<provider>:<model>"``
        string (or a ready provider plus env-built config) should use
        :meth:`from_model`, which reads the environment and merges
        ``tools``/``system_prompt`` with conflict checks. ``create`` performs
        no merging and reads no environment.

        ``system_prompt``/``agent_key`` use ``None`` to mean "take the
        ``AgentOptions`` default" (``""`` and ``DEFAULT_AGENT_KEY``), so an
        explicit empty string or the default key stays expressible;
        ``missing_session`` defaults to ``"error"`` exactly like
        ``AgentOptions`` and passes through directly.

        Subclassing is cooperative: ``cls(config, llm, options=...)`` is the
        only construction path, so ``MyAgent.create(...)`` returns a
        ``MyAgent`` whenever the subclass keeps the ``__init__`` signature
        (a Nova-style subclass with its own ``create`` is unaffected).

        Args:
            config: Runtime configuration.
            llm: Completion provider; a turn fails clearly when omitted.
            session: Session store; a fresh in-memory one when omitted.
            tools: Tool registry; a fresh empty one when omitted.
            events: Event bus; a fresh one when omitted.
            system_prompt: Model-facing prompt; ``None`` keeps the default.
            agent_key: Identity key; ``None`` keeps the default.
            parent_agent: In-memory parent used by hierarchy lookups.
            is_sub_agent: Marks a delegated child.
            depth: Delegation depth for spawn limits.
            allowed_tools: Visible tool subset, if restricted.
            guardrails: Request-scoped loop observations.
            guardrails_factory: Rebuilds guardrails per request when set.
            ports: Host ports (compactor, approval, begin-turn hook, and
                the poll_inbox steer hook).
            missing_session: ``"error"`` raises ``SessionNotFoundError`` for an
                unknown id; ``"create"`` builds a new session instead.
            compaction: Shortcut building a ``DefaultCompactor`` over the
                in-memory session; mutually exclusive with
                ``ports.compactor``.
            approval_handler: Programmatic approval verdict per round-trip.

        Returns:
            A constructed agent of type ``cls``; synchronous, no I/O.
        """
        options = AgentOptions(
            session=session,
            tools=tools,
            events=events,
            **({"system_prompt": system_prompt} if system_prompt is not None else {}),
            **({"agent_key": agent_key} if agent_key is not None else {}),
            parent_agent=parent_agent,
            is_sub_agent=is_sub_agent,
            depth=depth,
            allowed_tools=allowed_tools,
            guardrails=guardrails,
            guardrails_factory=guardrails_factory,
            ports=ports,
            missing_session=missing_session,
            compaction=compaction,
            approval_handler=approval_handler,
        )
        return cls(config, llm, options=options)

    def replace_tool_registry(self, registry: ToolRegistry) -> None:
        """Replace the active tool registry.

        Args:
            registry: Prepared registry to install.
        """
        self.tool_registry = registry

    def interrupt(self) -> None:
        """Interrupt the current execution."""
        self._abort_event.set()
        log.info("Agent interrupted")

    def resolve_approval(
        self, approval_request_id: str, approved: bool, remember: bool = False
    ) -> bool:
        """Resolve a pending approval when the host supplied a manager.

        Args:
            approval_request_id: Identifier returned in the approval event.
            approved: Whether the action is allowed.
            remember: Whether the manager should remember the decision.

        Returns:
            True when a pending request was found and resolved.
        """
        return self._dispatcher.resolve_approval(
            approval_request_id, approved, remember, approval=self._approval
        )

    # Compatibility shims: tests and hosts call these private steps on the
    # agent, so they stay as one-line delegations to the collaborator. New
    # behaviour belongs on the collaborator, not on a new shell here.
    async def _stop_if_aborted(self) -> dict[str, Any] | None:
        """Return a done payload when execution should stop."""
        return await self._runner._stop_if_aborted()

    def _reset_guardrails(self) -> None:
        """Scope loop observations to the request that is about to run."""
        if self._guardrails_factory is not None:
            self._guardrails = self._guardrails_factory()
        elif self._guardrails is not None:
            self._guardrails.reset()

    def on(self, event: AgentEvent, handler: Callable[..., object]) -> None:
        """Subscribe to an in-process agent event.

        Args:
            event: Event to observe.
            handler: Sync or async callback invoked with event and payload.
        """
        self._events.on(event, handler)

    def off(self, event: AgentEvent, handler: Callable[..., object]) -> None:
        """Remove an in-process event subscription.

        Args:
            event: Event previously subscribed to.
            handler: Callback to remove.
        """
        self._events.off(event, handler)

    async def _emit_approval(self, data: dict) -> None:
        """Emit an approval request, then schedule the programmatic handler.

        The event payload stays the original dict, so UI subscribers see
        exactly what the stream carries. When ``AgentOptions.approval_handler``
        is set (and an approval manager exists to resolve against), the
        handler runs as a background task: it receives an
        :class:`ApprovalRequest` and its verdict resolves the request. A
        handler racing a manual :meth:`resolve_approval` settles first-wins
        (a late resolve is a harmless no-op: the manager discards answered
        requests). Handler errors fail closed (deny) and never reach the
        event loop. Tasks are held in ``_approval_tasks`` until done so
        they are not garbage-collected mid-flight.

        Args:
            data: Raw approval payload built by the tool behavior.
        """
        await self._dispatcher.emit_approval(
            data, approval=self._approval, handler=self._approval_handler
        )

    async def _run_approval_handler(
        self,
        handler: Callable[[ApprovalRequest], Awaitable[bool]],
        request: ApprovalRequest,
    ) -> None:
        """Await one approval handler and resolve its request fail-closed.

        Args:
            handler: Programmatic verdict callback from ``AgentOptions``.
            request: Typed request the handler decides on.
        """
        await self._dispatcher.run_approval_handler(
            handler, request, approval=self._approval
        )

    async def chat_stream(
        self,
        user_input: str,
        session_id: str | None = None,
        attachments: list[dict] | None = None,
        workspace_dir: str | None = None,
        project_id: str | None = None,
        message_variant: str | None = None,
        display_text: str | None = None,
        regenerate: bool = False,
    ) -> AsyncGenerator[AgentEventFrame, None]:
        """Stream one user request through preparation, model turns, and tools.

        Args:
            user_input: User text or document reference.
            session_id: Session to resume; a new session is created when omitted.
            attachments: Client attachment payloads.
            workspace_dir: Workspace associated with the request.
            project_id: Optional project associated with the workspace.
            message_variant: Client-defined message variant.
            display_text: Transcript text when it differs from model-facing content.
            regenerate: Replace the last assistant response instead of appending.

        Yields:
            Session, text, reasoning, tool, and terminal event frames.

        Raises:
            ValueError: If regeneration is requested without a user turn.
            MissingProviderError: If the agent has no LLM provider.
        """
        options = ChatOptions(
            attachments=attachments,
            workspace_dir=workspace_dir,
            project_id=project_id,
            message_variant=message_variant,
            display_text=display_text,
            regenerate=regenerate,
        )
        async for frame in self._stream_request(user_input, session_id, options):
            yield frame

    async def stream(
        self,
        user_input: str,
        session_id: str | None = None,
        attachments: list[dict] | None = None,
        workspace_dir: str | None = None,
        project_id: str | None = None,
        message_variant: str | None = None,
        display_text: str | None = None,
        regenerate: bool = False,
        include_lifecycle: bool = False,
    ) -> AsyncGenerator[TypedAgentEvent, None]:
        """Stream one user request as typed events.

        A thin adapter over :meth:`chat_stream`: every frame is mapped with
        :func:`map_frame <novakit.events.typed.map_frame>`, so the turn loop,
        bus behavior, frame sequence, and payloads are unchanged. ``SESSION``
        always surfaces as ``SessionStarted``, even when ``include_lifecycle``
        is ``False`` (it announces the request, it is not a render-channel
        marker).

        Args:
            user_input: User text or document reference.
            session_id: Session to resume; a new session is created when omitted.
            attachments: Client attachment payloads.
            workspace_dir: Workspace associated with the request.
            project_id: Optional project associated with the workspace.
            message_variant: Client-defined message variant.
            display_text: Transcript text when it differs from model-facing content.
            regenerate: Replace the last assistant response instead of appending.
            include_lifecycle: Yield render-channel markers (turn/text/
                reasoning start/end) as ``RawEvent`` instead of skipping them.

        Yields:
            Typed events in wire order; frames with no dedicated type
            surface as ``RawEvent``.

        Raises:
            ValueError: If regeneration is requested without a user turn.
            MissingProviderError: If the agent has no LLM provider.
        """
        async for typed in typed_stream(
            self.chat_stream(
                user_input,
                session_id=session_id,
                attachments=attachments,
                workspace_dir=workspace_dir,
                project_id=project_id,
                message_variant=message_variant,
                display_text=display_text,
                regenerate=regenerate,
            ),
            include_lifecycle=include_lifecycle,
        ):
            yield typed

    async def _stream_request(
        self,
        user_input: str,
        session_id: str | None,
        options: ChatOptions,
        stats: _RunStats | None = None,
    ) -> AsyncGenerator[AgentEventFrame, None]:
        """Drive one request through preparation, announcement, and the loop.

        Shared by ``chat_stream`` (streaming) and ``run`` (one-shot): both
        observe identical frames, and only ``run`` passes a stats collector.
        """
        async for frame in self._runner.stream_request(
            user_input, session_id, options, stats
        ):
            yield frame

    async def run(
        self,
        user_input: str,
        session_id: str | None = None,
        price_lookup: Callable[[str], Mapping[str, float] | None] | None = None,
    ) -> RunResult:
        """Run one request and collect its frames into a single result.

        Consumes the same frames ``chat_stream`` yields without duplicating
        the turn loop: ``chat_stream``'s signature, frame sequence, and
        payloads are unchanged. Like ``chat_stream``, one request at a time
        per agent remains the supported mode; the stats collector is
        per-call, but the session, abort signal, and provider stream
        underneath are still single-flight.

        Args:
            user_input: User text for this request.
            session_id: Session to resume; a new session is created when
                omitted. Passed straight through to ``chat_stream``.
            price_lookup: Optional model-to-price mapping (keys ``input``,
                ``output``, ``cache_read`` from ``novakit.pricing``) used to
                estimate ``cost`` for ``config.model``. When omitted, or when
                the lookup returns ``None``, ``cost`` is ``None``.

        Returns:
            The request's text, session id, stop reason, usage, paired tool
            calls, optional cost, and optional error.

        Raises:
            MissingProviderError: If the agent has no LLM provider; raised
                before any session is created or message written.
        """
        collector = RunCollector()
        async for event, data in self._stream_request(
            user_input, session_id, ChatOptions(), collector.stats
        ):
            collector.observe(event, data)
        return collector.finish(price_lookup=price_lookup, model=self.config.model)

    def conversation(self, session_id: str | None = None) -> Conversation:
        """Bind this agent to a session id for back-and-forth turns.

        Args:
            session_id: Session to resume; ``None`` starts a new chat on
                the first ``run``/``stream`` call.

        Returns:
            A thin wrapper holding only the session id.
        """
        return Conversation(agent=self, session_id=session_id)

    async def _prepare_request(
        self,
        user_input: str,
        session_id: str | None,
        options: ChatOptions,
    ) -> PreparedRequest:
        """Resolve the session and build the user message without emitting events."""
        return await self._runner._prepare_request(user_input, session_id, options)

    async def _start_request(
        self, prepared: PreparedRequest
    ) -> AsyncGenerator[AgentEventFrame, None]:
        """Announce and persist the user message, then open a host checkpoint."""
        async for frame in self._runner._start_request(prepared):
            yield frame

    async def _drain_steer_inbox(self, session_id: str) -> dict[str, Any] | None:
        """Poll the host inbox once and persist anything it returns.

        Args:
            session_id: Session whose inbox is drained.

        Returns:
            The STEER event payload when messages were injected, else None.
            A missing port, a set abort flag, an empty inbox, and a failing
            port all return None so the caller keeps its existing path.
        """
        return await self._runner._drain_steer_inbox(session_id)

    async def _run_request(
        self, prepared: PreparedRequest, stats: _RunStats | None = None
    ) -> AsyncGenerator[AgentEventFrame, None]:
        """Run compaction and model/tool turns until the request terminates."""
        async for frame in self._runner._run_request(prepared, stats=stats):
            yield frame

    async def _run_turn(
        self,
        turn_count: int,
        tool_schemas: list[dict[str, Any]] | None,
        group_id: str | None = None,
        loaded_messages: list | None = None,
        stats: _RunStats | None = None,
    ) -> AsyncGenerator[AgentEventFrame, None]:
        """Run one model response and any tool calls it requested."""
        async for frame in self._runner._run_turn(
            turn_count,
            tool_schemas,
            group_id=group_id,
            loaded_messages=loaded_messages,
            stats=stats,
        ):
            yield frame

    async def _start_completion_stream(
        self,
        turn_count: int,
        tool_schemas: list[dict[str, Any]] | None,
        loaded_messages: list | None,
    ) -> AsyncGenerator[ChatStreamEvent, None]:
        """Build provider messages and open one model stream."""
        return await self._runner._start_completion_stream(
            turn_count, tool_schemas, loaded_messages
        )

    def normalize_tool_arguments(self, tool_calls: list) -> None:
        """Repair model-supplied tool arguments before persistence or execution."""
        repair_tool_arguments(self.tool_registry, tool_calls)

    def _executable_tool_calls(self, tool_calls: list, turn_count: int) -> list:
        """Drop calls whose arguments cannot be parsed before execution."""
        return self._runner._executable_tool_calls(tool_calls, turn_count)

    async def _invoke_tools(
        self,
        tool_calls: list,
        group_id: str | None,
        turn_count: int,
    ) -> AsyncGenerator[AgentEventFrame, None]:
        """Execute one model turn's tool calls and forward their event frames."""
        async for frame in self._runner._invoke_tools(tool_calls, group_id, turn_count):
            yield frame

    def register_tool(self, func: Callable, name: str | None = None) -> None:
        """Register one tool for this agent.

        Args:
            func: Tool callable carrying optional registry metadata.
            name: Optional registry name override.
        """
        self.tool_registry.register(func, name)

    async def compact_now(self, session_id: str) -> dict[str, Any]:
        """Force one compaction pass outside a normal turn.

        Args:
            session_id: Session to compact.

        Returns:
            ``{"compacted": bool}``.

        Raises:
            FileNotFoundError: When the session does not exist.
            RuntimeError: When no provider is configured.
        """
        return await self._runner.compact_now(session_id)


__all__ = [
    "Agent",
    "AgentConfig",
    "AgentOptions",
    "AgentRuntimeDependencies",
    "ChatOptions",
    "Conversation",
    "CoreConfig",
    "ErrorInfo",
    "MissingProviderError",
    "PreparedRequest",
    "RunResult",
    "RunUsage",
    "ToolCallRecord",
]

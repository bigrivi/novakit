"""Standalone in-memory agent runtime usable by hosts through adapters."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import uuid
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Collection,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol

from novakit.agent.compaction import CompactionError
from novakit.agent.config import AgentConfig, CoreAgentConfig, CoreConfig
from novakit.agent.messages import build_user_message, count_user_turns
from novakit.agent.ports import AgentPorts, BeginTurn, Compactor, PollInbox
from novakit.agent.run_result import (
    Conversation,
    ErrorInfo,
    RunResult,
    RunUsage,
    ToolCallRecord,
    _RunStats,
    _ToolCallTracker,
)
from novakit.agent.services import NoopBackground, StaticPromptProvider
from novakit.agent.session import AgentSession, AgentSessionContext, BackgroundHooks
from novakit.agent.state import TurnState
from novakit.agent.tool_guardrails import ToolGuardrails
from novakit.agent.tool_invoker import ToolInvoker, has_parsable_arguments
from novakit.compaction.config import CompactionConfig
from novakit.constants import DEFAULT_AGENT_KEY
from novakit.events import AgentEvent, AgentEventFrame, EventBus
from novakit.events import done_payload as _done_payload
from novakit.events import error_payload as _error_payload
from novakit.events.typed import RawEvent, TypedAgentEvent, map_frame
from novakit.llm import ChatStreamEvent, LLMProvider
from novakit.llm.factory import (
    ProviderFactory,
    create_provider,
    normalize_provider_name,
)
from novakit.pricing import estimate_cost_from_prices
from novakit.session import InMemorySession
from novakit.session.models import (
    Message,
    SessionContext,
    decode_display_text,
    encode_display_text,
)
from novakit.session.protocol import SessionProtocol
from novakit.tools.approval import (
    ApprovalManager,
    ApprovalRequest,
    InMemoryApprovalManager,
)
from novakit.tools.registry import ToolRegistry

log = logging.getLogger(__name__)


class MissingProviderError(RuntimeError):
    """Raised when a turn needs an LLM provider but none was configured."""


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


class _Messaging(Protocol):
    def apply_active_workspace(self, session: SessionContext | None) -> None: ...

    async def build_messages(self, loaded_messages: list | None = None) -> list: ...


@dataclass
class AgentOptions:
    """Optional dependencies for a standalone in-memory agent."""

    session: SessionProtocol | None = None
    tools: ToolRegistry | None = None
    events: EventBus | None = None
    system_prompt: str = ""
    agent_key: str = DEFAULT_AGENT_KEY
    parent_agent: Agent | None = None
    is_sub_agent: bool = False
    depth: int = 0
    allowed_tools: frozenset[str] | None = None
    guardrails: ToolGuardrails | None = None
    guardrails_factory: Callable[[], ToolGuardrails] | None = None
    ports: AgentPorts | None = None
    missing_session: Literal["create", "error"] = "error"
    # Compaction shortcut: build a DefaultCompactor over the (in-memory)
    # session instead of hand-wiring ports. Mutually exclusive with
    # ports.compactor; rejected for non-in-memory sessions.
    compaction: CompactionConfig | None = None
    # Programmatic approval verdict: called with an ApprovalRequest for each
    # approval round-trip after the APPROVAL_REQUIRED bus emit. Coexists
    # with UI handlers (the event still fires); a race with a manual
    # resolve_approval is settled first-wins by the manager. Exceptions
    # fail closed (deny). Trailing field: older positional construction
    # of AgentOptions keeps binding.
    approval_handler: Callable[[ApprovalRequest], Awaitable[bool]] | None = None


@dataclass(frozen=True)
class AgentRuntimeDependencies:
    """Fully wired services supplied by a host adapter to the shared runtime."""

    config: CoreConfig
    llm: LLMProvider | None
    session: SessionProtocol
    tool_registry: ToolRegistry
    events: EventBus
    agent_key: str
    is_sub_agent: bool
    allowed_tools: frozenset[str] | None
    state: TurnState
    background_tasks: set[asyncio.Task]
    messaging: _Messaging
    background: BackgroundHooks
    session_service: AgentSession
    compactor: Compactor | None
    approval: ApprovalManager | None
    guardrails: ToolGuardrails | None
    begin_turn: BeginTurn
    guardrails_factory: Callable[[], ToolGuardrails] | None = None
    # Programmatic approval verdict; trailing with a default so hosts that
    # build this graph positionally keep working.
    approval_handler: Callable[[ApprovalRequest], Awaitable[bool]] | None = None
    # Steer inbox; trailing with a default so positional construction keeps
    # working. Checked when a turn completes with reason "completed".
    poll_inbox: PollInbox | None = None


@dataclass(frozen=True)
class ChatOptions:
    """Optional inputs that shape one chat request."""

    attachments: list[dict] | None = None
    workspace_dir: str | None = None
    project_id: str | None = None
    message_variant: str | None = None
    display_text: str | None = None
    regenerate: bool = False


@dataclass(frozen=True)
class PreparedRequest:
    """User input and session state prepared before the model loop starts."""

    current_session: SessionContext
    session_id: str
    user_input: str
    message_text: str
    image_data: list[str]
    display: str
    user_message: Message | None
    stale_ids: list[str]
    regenerate: bool
    attachment_count: int
    message_variant: str | None


def _noop_begin_turn(
    session_id: str,
    checkpoint_id: str,
    label: str,
    workspace: str | None,
) -> None:
    """Do nothing when the host does not provide checkpoint recording.

    Args:
        session_id: Active session identifier.
        checkpoint_id: User message identifier.
        label: Display label for the turn.
        workspace: Active workspace, if any.
    """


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
        """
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
        self._approval_tasks: set[asyncio.Task[None]] = set()
        self._abort_event = asyncio.Event()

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
        if llm is not None and provider_options:
            raise ValueError(
                "Agent.from_model: pass either llm= or provider_options=, not both"
            )
        prefix: str | None = None
        bare = model
        if ":" in model:
            raw_prefix, rest = model.split(":", 1)
            prefix = raw_prefix.strip().lower()
            bare = rest.strip()
            if not prefix:
                raise ValueError(
                    f"Agent.from_model: model {model!r} has an empty provider "
                    "prefix before ':'"
                )
            if not bare:
                raise ValueError(
                    f"Agent.from_model: model {model!r} has an empty model name "
                    "after the provider prefix"
                )
        if llm is None:
            extra: Collection[str] | None = providers.keys() if providers else None
        else:
            claimed_name = (getattr(llm, "provider_name", "") or "").strip()
            extra = (
                {*(providers.keys() if providers else ()), claimed_name}
                if claimed_name
                else (providers.keys() if providers else None)
            )
        normalized = normalize_provider_name(prefix, extra=extra) if prefix else None
        if llm is None and normalized is None:
            raise ValueError(
                f"Agent.from_model: model {model!r} names no provider; use "
                "'<provider>:<model>' with one of openai, "
                "openai-responses/openai-response, anthropic, ollama, "
                "or pass a ready provider as llm="
            )
        if llm is None:
            assert normalized is not None
            forwarded = dict(provider_options or {})
            api_key = forwarded.pop("api_key", None)
            base_url = forwarded.pop("base_url", None)
            llm = create_provider(
                normalized,
                api_key=api_key,
                base_url=base_url,
                providers=providers,
                **forwarded,
            )
        else:
            claimed = getattr(llm, "provider_name", "") or ""
            if normalized is not None and claimed and normalized != claimed:
                raise ValueError(
                    f"Agent.from_model: model prefix {prefix!r} (normalized "
                    f"{normalized!r}) does not match llm.provider_name "
                    f"{claimed!r}"
                )
        provider_name = (getattr(llm, "provider_name", "") or "") or normalized or ""
        base = options or AgentOptions()
        if tools is not None and base.tools is not None:
            raise ValueError(
                "Agent.from_model: pass tools either as tools= or via "
                "options.tools, not both"
            )
        if isinstance(tools, ToolRegistry):
            registry: ToolRegistry | None = tools
        elif tools is not None:
            registry = ToolRegistry()
            seen: set[str] = set()
            for func in tools:
                metadata = getattr(func, "__novakit_tool__", None) or {}
                tool_name = metadata.get("name", "") or getattr(func, "__name__", "")
                if not tool_name:
                    raise ValueError(
                        "Agent.from_model: tool functions must be named or "
                        "@tool-decorated"
                    )
                if tool_name in seen:
                    raise ValueError(f"Agent.from_model: duplicate tool {tool_name!r}")
                seen.add(tool_name)
                registry.register(func)
        else:
            registry = base.tools
        prompt = system_prompt or ""
        base_prompt = base.system_prompt or ""
        if prompt and base_prompt:
            raise ValueError(
                "Agent.from_model: pass system_prompt either directly or via "
                "options.system_prompt, not both"
            )
        merged = replace(base, system_prompt=prompt or base_prompt, tools=registry)
        return cls(
            CoreAgentConfig(
                model=bare, provider=provider_name, max_iterations=max_iterations
            ),
            llm,
            options=merged,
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
        if self._approval is None:
            return False
        return self._approval.resolve(approval_request_id, approved, remember)

    async def _stop_if_aborted(self) -> dict[str, Any] | None:
        """Return a done payload when execution should stop."""
        if self._abort_event.is_set():
            return _done_payload("stopped", "Stopped by user")
        return None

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
        await self._events.emit(AgentEvent.APPROVAL_REQUIRED, data)
        handler = self._approval_handler
        if handler is None or self._approval is None:
            return
        try:
            request = ApprovalRequest.from_dict(data)
        except ValueError:
            log.error("approval payload has no request id; skipping handler")
            return
        task = asyncio.create_task(
            self._run_approval_handler(handler, request),
            name=f"approval_{request.id}",
        )
        self._approval_tasks.add(task)
        task.add_done_callback(self._approval_tasks.discard)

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
        try:
            approved = await handler(request)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.error(
                "approval handler failed for request %s; denying",
                request.id,
                exc_info=True,
            )
            approved = False
        try:
            self.resolve_approval(request.id, bool(approved))
        except Exception:
            log.error(
                "approval resolve failed for request %s",
                request.id,
                exc_info=True,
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
        async for event, data in self.chat_stream(
            user_input,
            session_id=session_id,
            attachments=attachments,
            workspace_dir=workspace_dir,
            project_id=project_id,
            message_variant=message_variant,
            display_text=display_text,
            regenerate=regenerate,
        ):
            typed = map_frame(event, data)
            if typed is None:
                if include_lifecycle:
                    yield RawEvent(event=event, data=data)
                continue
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
        if self.llm is None:
            raise MissingProviderError("Agent has no LLM provider")
        self._abort_event.clear()
        self._reset_guardrails()
        self.state.overflow_recovered = False
        prepared = await self._prepare_request(user_input, session_id, options)
        async for frame in self._start_request(prepared):
            yield frame
        async for frame in self._run_request(prepared, stats=stats):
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
        stats = _RunStats()
        tracker = _ToolCallTracker()
        resolved_session: str | None = None
        text: str | None = None
        stop_reason = ""
        error: ErrorInfo | None = None
        async for event, data in self._stream_request(
            user_input, session_id, ChatOptions(), stats
        ):
            if event is AgentEvent.SESSION:
                if isinstance(data, str):
                    resolved_session = data
            elif event is AgentEvent.TOOL_CALL:
                tracker.add_call(data.id, data.name, data.arguments)
            elif event is AgentEvent.TOOL_RESULT:
                payload = data if isinstance(data, dict) else {}
                result = payload.get("result")
                tracker.add_result(
                    str(payload.get("tool_call_id") or ""),
                    getattr(result, "content", ""),
                    bool(getattr(result, "success", False)),
                )
            elif event is AgentEvent.DONE:
                payload = data if isinstance(data, dict) else {}
                reason = payload.get("reason", "")
                stop_reason = reason if isinstance(reason, str) else ""
                content = payload.get("content")
                text = content if isinstance(content, str) else None
            elif event is AgentEvent.ERROR:
                payload = data if isinstance(data, dict) else {}
                reason = payload.get("reason", "error")
                reason = reason if isinstance(reason, str) else "error"
                message = payload.get("message", "")
                message = message if isinstance(message, str) else ""
                stop_reason = (
                    "max_iterations" if reason == "max_iterations" else "error"
                )
                error = ErrorInfo(reason=reason, message=message)
        usage = stats.build()
        cost: float | None = None
        if price_lookup is not None:
            cost = estimate_cost_from_prices(
                price_lookup(self.config.model),
                usage.tokens_input,
                usage.tokens_output,
                usage.cache_read_tokens,
            )
        return RunResult(
            text=text,
            session_id=resolved_session,
            stop_reason=stop_reason,
            usage=usage,
            tool_calls=tracker.records,
            cost=cost,
            error=error,
        )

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
        current_session = await self.session_service.resolve_session(
            session_id,
            "" if options.regenerate else user_input,
            options.workspace_dir,
            options.project_id,
        )
        resolved_session_id = current_session.id
        self.messaging.apply_active_workspace(current_session)

        stale_ids: list[str] = []
        user_message: Message | None = None
        if options.regenerate:
            history = await self.session.get_messages()
            index = next(
                (
                    position
                    for position in range(len(history) - 1, -1, -1)
                    if history[position].role == "user"
                    and not history[position].summary
                ),
                None,
            )
            if index is None:
                raise ValueError("No user message to regenerate.")
            user_message = history[index]
            stale_ids = [message.id for message in history[index + 1 :]]
            message_text = user_message.content
            image_data = user_message.images or []
            display = decode_display_text(user_message.data) or message_text
            resolved_input = display
        else:
            message_text, image_data, display = await asyncio.to_thread(
                build_user_message,
                user_input,
                options.attachments,
                options.display_text,
            )
            resolved_input = user_input

        return PreparedRequest(
            current_session=current_session,
            session_id=resolved_session_id,
            user_input=resolved_input,
            message_text=message_text,
            image_data=image_data,
            display=display,
            user_message=user_message,
            stale_ids=stale_ids,
            regenerate=options.regenerate,
            attachment_count=len(options.attachments or []),
            message_variant=options.message_variant,
        )

    async def _start_request(
        self, prepared: PreparedRequest
    ) -> AsyncGenerator[AgentEventFrame, None]:
        """Announce and persist the user message, then open a host checkpoint."""
        yield AgentEvent.SESSION, prepared.session_id
        await self._events.emit(AgentEvent.START, prepared.user_input)
        yield AgentEvent.START, prepared.user_input

        log.info(
            "[Session %s] Chat start agent=%s provider=%s model=%s workspace=%s "
            "input_chars=%d attachments=%d regenerate=%s",
            prepared.session_id,
            self.agent_key,
            self.effective_provider,
            self.config.model,
            self.state.workspace or "",
            len(prepared.message_text),
            prepared.attachment_count,
            prepared.regenerate,
        )
        user_message = prepared.user_message
        if prepared.regenerate:
            if prepared.stale_ids:
                await self.session.rollback_messages(
                    prepared.stale_ids, session_id=prepared.session_id
                )
        else:
            user_message = await self.session.add_message(
                role="user",
                content=prepared.message_text,
                images=prepared.image_data or None,
                variant=prepared.message_variant,
                data=encode_display_text(prepared.display, prepared.message_text),
            )
        if user_message is None:
            raise RuntimeError("chat turn has no user message")
        maybe_awaitable = self._begin_turn(
            session_id=prepared.session_id,
            checkpoint_id=user_message.id,
            label=prepared.display or prepared.message_text,
            workspace=self.state.workspace,
        )
        if inspect.isawaitable(maybe_awaitable):
            await maybe_awaitable

    async def _drain_steer_inbox(self, session_id: str) -> dict[str, Any] | None:
        """Poll the host inbox once and persist anything it returns.

        Args:
            session_id: Session whose inbox is drained.

        Returns:
            The STEER event payload when messages were injected, else None.
            A missing port, a set abort flag, an empty inbox, and a failing
            port all return None so the caller keeps its existing path.
        """
        if self._poll_inbox is None or self._abort_event.is_set():
            return None
        try:
            injected = await self._poll_inbox(session_id)
        except Exception:
            log.exception("[Session %s] poll_inbox failed; ending turn", session_id)
            return None
        if not injected:
            return None
        message_ids: list[str] = []
        texts: list[str] = []
        displays: list[str] = []
        injected_messages: list[dict[str, Any]] = []
        for item in injected:
            stored = await self.session.add_message(
                role="user",
                content=item.content,
                images=item.images,
                variant="steer",
                data=encode_display_text(item.display_text, item.content),
            )
            message_ids.append(stored.id)
            texts.append(item.content)
            displays.append(item.display_text or item.content)
            injected_messages.append(
                {
                    "id": stored.id,
                    "content": item.content,
                    "display_text": item.display_text or item.content,
                }
            )
        payload = {
            "message_ids": message_ids,
            "messages": injected_messages,
            "count": len(message_ids),
            "text": "\n\n".join(texts),
            "display_text": "\n\n".join(displays),
        }
        await self._events.emit(AgentEvent.STEER, payload)
        return payload

    async def _run_request(
        self, prepared: PreparedRequest, stats: _RunStats | None = None
    ) -> AsyncGenerator[AgentEventFrame, None]:
        """Run compaction and model/tool turns until the request terminates."""
        session_id = prepared.session_id
        current_session = prepared.current_session
        tool_schemas = (
            self.tool_registry.get_schema() if self.tool_registry.tools else None
        )
        session_messages = await self.session.get_messages()
        run_group_id = uuid.uuid4().hex
        turn_count = 0
        request_tool_calls = 0
        request_messages_before = len(session_messages)
        await self.session_service.record_session_route()

        for _ in range(self.config.max_iterations):
            turn_count += 1
            if turn_count > 1:
                session_messages = await self.session.get_messages()

            llm = self.llm
            if llm is None:
                raise MissingProviderError("Agent has no LLM provider")
            if self._compactor is not None:
                try:
                    async for event, data in self._compactor.maybe_compact(
                        session_messages,
                        current_session,
                        llm,
                        self._events.emit,
                        tools=tool_schemas,
                    ):
                        yield event, data
                except CompactionError as error:
                    log.error("[Session %s] Compaction failed: %s", session_id, error)
                    yield (
                        AgentEvent.ERROR,
                        _error_payload("compaction_error", str(error)),
                    )
                    return
                if self._compactor.compacted:
                    session_messages = await self.session.get_messages()

            log.info("[Turn %d] Start", turn_count)
            await self._events.emit(AgentEvent.TURN_START, {"turn": turn_count})
            yield AgentEvent.TURN_START, {"turn": turn_count}

            done_payload = None
            retry_after_compaction = False
            turn_tool_calls = 0
            async for event, data in self._run_turn(
                turn_count,
                tool_schemas,
                group_id=run_group_id,
                loaded_messages=session_messages,
                stats=stats,
            ):
                if event == AgentEvent.TOOL_CALL:
                    turn_tool_calls += 1
                if event == AgentEvent.DONE:
                    done_payload = data
                elif event == AgentEvent.ERROR:
                    message = data.get("message") if isinstance(data, dict) else data
                    if self.session_service.try_overflow_recovery(message):
                        retry_after_compaction = True
                        break
                    log.error(
                        "[Session %s] Agent error: %s",
                        session_id,
                        message,
                    )
                    yield event, data
                    return
                else:
                    yield event, data

            if retry_after_compaction:
                log.info(
                    "[Turn %d] End (rejected as too large; retrying after compaction)",
                    turn_count,
                )
                await self._events.emit(AgentEvent.TURN_END, {"turn": turn_count})
                yield AgentEvent.TURN_END, {"turn": turn_count}
                steer_payload = await self._drain_steer_inbox(session_id)
                if steer_payload is not None:
                    yield AgentEvent.STEER, steer_payload
                continue

            log.info("[Turn %d] End", turn_count)
            await self._events.emit(AgentEvent.TURN_END, {"turn": turn_count})
            yield AgentEvent.TURN_END, {"turn": turn_count}
            request_tool_calls += turn_tool_calls

            # Step boundary: deliver steers after every model/tool turn, not
            # only when the model would otherwise finish. A completed turn
            # with pending steers continues instead of emitting DONE; a
            # tool-only turn (done_payload is None) just carries them into
            # the next iteration, which reloads the session messages.
            reason = (
                done_payload.get("reason", "") if isinstance(done_payload, dict) else ""
            )
            if done_payload is None or reason == "completed":
                steer_payload = await self._drain_steer_inbox(session_id)
                if steer_payload is not None:
                    yield AgentEvent.STEER, steer_payload
                    if done_payload is not None:
                        continue

            if done_payload is not None:
                log.info("[Session %s] Done reason=%s", session_id, reason)
                if reason in ("completed", "requires_input"):
                    self.background.maybe_schedule_memory_review(
                        count_user_turns(session_messages)
                    )
                await self.background.schedule_request_learning(
                    request_tool_calls, request_messages_before
                )
                await self._events.emit(AgentEvent.DONE, done_payload)
                yield AgentEvent.DONE, done_payload
                return

        error_payload = _error_payload("max_iterations", "Maximum iterations reached")
        await self._events.emit(AgentEvent.ERROR, error_payload)
        log.warning("[Turn %d] Maximum iterations reached", turn_count)
        yield AgentEvent.ERROR, error_payload

    async def _run_turn(
        self,
        turn_count: int,
        tool_schemas: list[dict[str, Any]] | None,
        group_id: str | None = None,
        loaded_messages: list | None = None,
        stats: _RunStats | None = None,
    ) -> AsyncGenerator[AgentEventFrame, None]:
        """Run one model response and any tool calls it requested."""
        stop_payload = await self._stop_if_aborted()
        if stop_payload:
            yield AgentEvent.DONE, stop_payload
            return

        from novakit.agent.llm_stream import TurnOutcome, TurnStreamReader

        reader = TurnStreamReader(
            emit=self._events.emit,
            stop_if_aborted=self._stop_if_aborted,
            turn_count=turn_count,
        )
        async for event, data in reader.consume(
            await self._start_completion_stream(
                turn_count, tool_schemas, loaded_messages
            )
        ):
            if event == AgentEvent.ERROR:
                await self.session_service.persist_failed_turn(reader, group_id)
            yield event, data
        if stats is not None:
            stats.add(
                reader.tokens_input, reader.tokens_output, reader.cache_read_tokens
            )
        if reader.outcome is not TurnOutcome.CONTINUE:
            return

        stop_payload = await self._stop_if_aborted()
        if stop_payload:
            yield AgentEvent.DONE, stop_payload
            return
        tool_calls = self._executable_tool_calls(
            reader.collected_tool_calls(), turn_count
        )
        self.normalize_tool_arguments(tool_calls)
        await self.session_service.persist_assistant_message(
            reader, tool_calls, group_id
        )
        if not tool_calls:
            payload = _done_payload("completed", reader.final_content)
            yield AgentEvent.DONE, payload
            return

        async for event, data in self._invoke_tools(tool_calls, group_id, turn_count):
            yield event, data

    async def _start_completion_stream(
        self,
        turn_count: int,
        tool_schemas: list[dict[str, Any]] | None,
        loaded_messages: list | None,
    ) -> AsyncGenerator[ChatStreamEvent, None]:
        """Build provider messages and open one model stream."""
        messages = await self.messaging.build_messages(loaded_messages=loaded_messages)
        current_session = self.session.get_current_session()
        session_id = current_session.id if current_session else None
        llm = self.llm
        if llm is None:
            raise MissingProviderError("Agent has no LLM provider")
        log.info(
            "[Turn %d] Calling model=%s, tools=%d",
            turn_count,
            self.config.model,
            len(tool_schemas) if tool_schemas else 0,
        )
        return llm.chat_stream(
            messages=messages,
            model=self.config.model,
            tools=tool_schemas,
            abort_event=self._abort_event,
            session_id=session_id,
            reasoning_effort=self.config.reasoning_effort,
        )

    def normalize_tool_arguments(self, tool_calls: list) -> None:
        """Repair model-supplied tool arguments before persistence or execution."""
        for tool_call in tool_calls:
            name = getattr(tool_call, "name", None)
            raw = getattr(tool_call, "arguments", None)
            if not name or not isinstance(raw, str) or not raw:
                continue
            try:
                arguments = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(arguments, dict):
                continue
            try:
                normalized = self.tool_registry.behavior_for(name).normalize_input(
                    arguments
                )
            except Exception:
                log.exception(
                    "normalize_input failed for tool %s; keeping raw arguments", name
                )
                continue
            if normalized != arguments:
                tool_call.arguments = json.dumps(normalized, ensure_ascii=False)

    def _executable_tool_calls(self, tool_calls: list, turn_count: int) -> list:
        """Drop calls whose arguments cannot be parsed before execution."""
        executable = []
        for tool_call in tool_calls:
            if has_parsable_arguments(tool_call):
                executable.append(tool_call)
            else:
                log.warning(
                    "[Turn %d] Skipping tool call %s with invalid JSON arguments: %r",
                    turn_count,
                    tool_call.name,
                    tool_call.arguments,
                )
        return executable

    async def _invoke_tools(
        self,
        tool_calls: list,
        group_id: str | None,
        turn_count: int,
    ) -> AsyncGenerator[AgentEventFrame, None]:
        """Execute one model turn's tool calls and forward their event frames."""
        llm = self.llm
        if llm is None:
            raise MissingProviderError("Agent has no LLM provider")
        invoker = ToolInvoker(
            registry=self.tool_registry,
            session=self.session,
            approval=self._approval,
            guardrails=self._guardrails,
            llm=llm,
            model=self.config.model,
            provider=self.effective_provider,
            abort_event=self._abort_event,
            emit=self._events.emit,
            emit_approval=self._emit_approval,
            stop_if_aborted=self._stop_if_aborted,
            turn_count=turn_count,
        )
        async for event, data in invoker.run(tool_calls, group_id=group_id):
            yield event, data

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
        if not await self.session.load_session(session_id):
            raise FileNotFoundError(f"Session {session_id} not found")
        current = self.session.get_current_session()
        if current is None:
            raise FileNotFoundError(f"Session {session_id} not found")
        if self.llm is None:
            raise RuntimeError("Agent has no LLM provider to compact with")
        if self._compactor is None:
            return {"compacted": False}
        messages = await self.session.get_messages()
        self._compactor.force_next = True
        async for _event, _payload in self._compactor.maybe_compact(
            messages,
            current,
            self.llm,
            self._events.emit,
            tools=self.tool_registry.get_schema() if self.tool_registry.tools else None,
        ):
            pass
        return {"compacted": self._compactor.compacted}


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
    "build_user_message",
]

"""Turn loop behind :class:`Agent <novakit.agent.core.Agent>`.

``TurnRunner`` holds the request pipeline ``Agent.chat_stream`` drives
(prepare, announce, model/tool turns, steer polling, compaction). It reads
every mutable field (tool registry, guardrails, abort signal, session
services) through the :class:`TurnContext` it was handed on each call, so a
host replacing those fields after construction -- the same pattern
``Agent._initialize_runtime`` plus Nova-side post-assignment relies on --
keeps working without snapshotting. The context is a structural view of the
agent, not the agent itself: the loop depends only on what it declares here.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import uuid
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any, Protocol, TypedDict

from novakit.agent.compaction import CompactionError
from novakit.agent.errors import MissingProviderError
from novakit.agent.llm_stream import TurnOutcome, TurnStreamReader
from novakit.agent.messages import build_user_message, count_user_turns
from novakit.agent.ports import BeginTurn, Compactor, PollInbox
from novakit.agent.session import AgentSession, BackgroundHooks
from novakit.agent.state import TurnState
from novakit.agent.tool_guardrails import ToolGuardrails
from novakit.agent.tool_invoker import ToolInvoker, has_parsable_arguments
from novakit.agent.tool_stream import StreamingToolBatch, ToolCallEntry
from novakit.agent.types import ChatOptions, PreparedRequest, _Messaging
from novakit.events import AgentEvent, AgentEventFrame, EventBus
from novakit.events import done_payload as _done_payload
from novakit.events import error_payload as _error_payload
from novakit.llm import ChatStreamEvent, LLMProvider, ToolCall
from novakit.session.models import decode_display_text, encode_display_text
from novakit.session.protocol import SessionProtocol
from novakit.tools.approval import ApprovalManager
from novakit.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from novakit.agent.config import CoreConfig
    from novakit.agent.run_result import _RunStats

log = logging.getLogger(__name__)

__all__ = ["TurnContext", "TurnRunner"]


class TurnContext(Protocol):
    """Live agent fields the turn loop reads on every access.

    A structural view rather than the concrete agent: anything exposing these
    members can drive the loop. Underscored names are the agent's own private
    fields, declared here because the loop is part of that same agent.
    """

    llm: LLMProvider | None
    session: SessionProtocol
    session_service: AgentSession
    tool_registry: ToolRegistry
    state: TurnState
    config: CoreConfig
    messaging: _Messaging
    background: BackgroundHooks
    agent_key: str

    @property
    def effective_provider(self) -> str:
        """Provider key actually used for routing and logs."""
        ...

    _events: EventBus
    _abort_event: asyncio.Event
    _compactor: Compactor | None
    _poll_inbox: PollInbox | None
    _max_tool_concurrency: int | None
    _guardrails: ToolGuardrails | None
    _approval: ApprovalManager | None
    _begin_turn: BeginTurn

    def _reset_guardrails(self) -> None:
        """Scope loop observations to the request that is about to run."""
        ...

    async def _emit_approval(self, data: dict) -> None:
        """Emit an approval request and schedule its programmatic handler."""
        ...


def repair_tool_arguments(registry: ToolRegistry, tool_calls: list) -> None:
    """Repair model-supplied tool arguments using a tool registry.

    Args:
        registry: Registry whose per-tool behaviors normalize arguments.
        tool_calls: Tool calls to repair in place before persistence or
            execution.
    """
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
            normalized = registry.behavior_for(name).normalize_input(arguments)
        except Exception:
            log.exception(
                "normalize_input failed for tool %s; keeping raw arguments", name
            )
            continue
        if normalized != arguments:
            tool_call.arguments = json.dumps(normalized, ensure_ascii=False)


class TurnRunner:
    """Execute one request pipeline against a live TurnContext view.

    The runner reads mutable agent state through the context on every call,
    preserving replace-after-construction semantics without depending on the
    concrete Agent type.
    """

    def __init__(self, agent: TurnContext) -> None:
        """Bind the runner to its agent view without snapshotting any fields.

        Args:
            agent: Live view of the owning agent; every turn reads the
                current registry, guardrails, abort signal, and services.
        """
        self._agent = agent

    async def stream_request(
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
        agent = self._agent
        if agent.llm is None:
            raise MissingProviderError("Agent has no LLM provider")
        agent._abort_event.clear()
        agent._reset_guardrails()
        agent.state.overflow_recovered = False
        prepared = await self._prepare_request(user_input, session_id, options)
        async for frame in self._start_request(prepared):
            yield frame
        async for frame in self._run_request(prepared, stats=stats):
            yield frame

    async def _prepare_request(
        self,
        user_input: str,
        session_id: str | None,
        options: ChatOptions,
    ) -> PreparedRequest:
        """Resolve the session and build the user message without emitting events."""
        agent = self._agent
        current_session = await agent.session_service.resolve_session(
            session_id,
            "" if options.regenerate else user_input,
            options.workspace_dir,
            options.project_id,
        )
        resolved_session_id = current_session.id
        agent.messaging.apply_active_workspace(current_session)

        stale_ids: list[str] = []
        user_message = None
        if options.regenerate:
            history = await agent.session.get_messages()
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
        agent = self._agent
        yield AgentEvent.SESSION, prepared.session_id
        await agent._events.emit(AgentEvent.START, prepared.user_input)
        yield AgentEvent.START, prepared.user_input

        log.info(
            "[Session %s] Chat start agent=%s provider=%s model=%s workspace=%s "
            "input_chars=%d attachments=%d regenerate=%s",
            prepared.session_id,
            agent.agent_key,
            agent.effective_provider,
            agent.config.model,
            agent.state.workspace or "",
            len(prepared.message_text),
            prepared.attachment_count,
            prepared.regenerate,
        )
        user_message = prepared.user_message
        if prepared.regenerate:
            if prepared.stale_ids:
                await agent.session.rollback_messages(
                    prepared.stale_ids, session_id=prepared.session_id
                )
        else:
            user_message = await agent.session.add_message(
                role="user",
                content=prepared.message_text,
                images=prepared.image_data or None,
                variant=prepared.message_variant,
                data=encode_display_text(prepared.display, prepared.message_text),
            )
        if user_message is None:
            raise RuntimeError("chat turn has no user message")
        maybe_awaitable = agent._begin_turn(
            session_id=prepared.session_id,
            checkpoint_id=user_message.id,
            label=prepared.display or prepared.message_text,
            workspace=agent.state.workspace,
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
        agent = self._agent
        if agent._poll_inbox is None or agent._abort_event.is_set():
            return None
        try:
            injected = await agent._poll_inbox(session_id)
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
            stored = await agent.session.add_message(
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
        await agent._events.emit(AgentEvent.STEER, payload)
        return payload

    async def _run_request(
        self, prepared: PreparedRequest, stats: _RunStats | None = None
    ) -> AsyncGenerator[AgentEventFrame, None]:
        """Run compaction and model/tool turns until the request terminates."""
        agent = self._agent
        session_id = prepared.session_id
        current_session = prepared.current_session
        tool_schemas = (
            agent.tool_registry.get_schema() if agent.tool_registry.tools else None
        )
        session_messages = await agent.session.get_messages()
        run_group_id = uuid.uuid4().hex
        turn_count = 0
        request_tool_calls = 0
        request_messages_before = len(session_messages)
        await agent.session_service.record_session_route()

        for _ in range(agent.config.max_iterations):
            turn_count += 1
            if turn_count > 1:
                session_messages = await agent.session.get_messages()

            llm = agent.llm
            if llm is None:
                raise MissingProviderError("Agent has no LLM provider")
            if agent._compactor is not None:
                try:
                    async for event, data in agent._compactor.maybe_compact(
                        session_messages,
                        current_session,
                        llm,
                        agent._events.emit,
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
                if agent._compactor.compacted:
                    session_messages = await agent.session.get_messages()

            log.info("[Turn %d] Start", turn_count)
            await agent._events.emit(AgentEvent.TURN_START, {"turn": turn_count})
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
                    if (
                        turn_tool_calls == 0
                        and agent.session_service.try_overflow_recovery(message)
                    ):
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
                await agent._events.emit(AgentEvent.TURN_END, {"turn": turn_count})
                yield AgentEvent.TURN_END, {"turn": turn_count}
                steer_payload = await self._drain_steer_inbox(session_id)
                if steer_payload is not None:
                    yield AgentEvent.STEER, steer_payload
                continue

            log.info("[Turn %d] End", turn_count)
            await agent._events.emit(AgentEvent.TURN_END, {"turn": turn_count})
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
                    agent.background.maybe_schedule_memory_review(
                        count_user_turns(session_messages)
                    )
                await agent.background.schedule_request_learning(
                    request_tool_calls, request_messages_before
                )
                await agent._events.emit(AgentEvent.DONE, done_payload)
                yield AgentEvent.DONE, done_payload
                return

        error_payload = _error_payload("max_iterations", "Maximum iterations reached")
        await agent._events.emit(AgentEvent.ERROR, error_payload)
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
        """Run one model response and execute its completed tool calls live."""
        agent = self._agent
        stop_payload = await self._stop_if_aborted()
        if stop_payload:
            yield AgentEvent.DONE, stop_payload
            return

        reader = TurnStreamReader(
            emit=agent._events.emit,
            stop_if_aborted=self._stop_if_aborted,
            turn_count=turn_count,
        )
        stream = await self._start_completion_stream(
            turn_count, tool_schemas, loaded_messages
        )
        output: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=256)
        reader_terminal: list[AgentEventFrame] = []
        active_workers = 0
        seen_calls: set[str] = set()
        invoker = self._new_invoker(agent, turn_count)

        async def push(item: tuple[str, Any]) -> None:
            await output.put(item)

        batch = StreamingToolBatch(
            invoker,
            group_id,
            push,
            agent._events.emit,
            turn_count=turn_count,
            max_concurrency=agent._max_tool_concurrency,
        )

        async def handle_tool_call(tool_call: ToolCall) -> None:
            nonlocal active_workers
            if batch.stop_requested:
                return
            if not has_parsable_arguments(tool_call):
                log.warning(
                    "[Turn %d] Skipping tool call %s with invalid JSON arguments: %r",
                    turn_count,
                    tool_call.name,
                    tool_call.arguments,
                )
                return
            identifier = tool_call.id or tool_call.name
            if identifier and identifier in seen_calls:
                return
            repair_tool_arguments(agent.tool_registry, [tool_call])
            if identifier:
                seen_calls.add(identifier)
            await push(("frame", (AgentEvent.TOOL_CALL, tool_call)))
            active_workers += 1
            try:
                tool = agent.tool_registry.get(tool_call.name)
                await batch.start(
                    tool_call,
                    concurrent_safe=bool(tool is not None and tool.concurrent_safe),
                )
            except Exception:
                active_workers -= 1
                raise

        async def pump() -> None:
            try:
                async for event, data in reader.consume(stream):
                    if event is AgentEvent.TOOL_CALL:
                        await handle_tool_call(data)
                    elif event in (AgentEvent.DONE, AgentEvent.ERROR):
                        reader_terminal.append((event, data))
                        if (
                            event is AgentEvent.ERROR
                            and batch.pending > 0
                            and not agent._abort_event.is_set()
                        ):
                            # Cancel in-flight workers via the shared abort
                            # event. It stays set: the failed turn ends the
                            # request, and the next request clears it at
                            # start, so a user interrupt landing in this
                            # window can never be silently discarded.
                            agent._abort_event.set()
                    else:
                        await push(("frame", (event, data)))
            finally:
                await push(("stream_done", None))

        stream_task = asyncio.create_task(pump(), name="llm_stream_pump")
        stream_done = False
        closing = False
        try:
            while not (stream_done and active_workers == 0):
                kind, payload = await output.get()
                if kind == "frame":
                    yield payload
                elif kind == "stream_done":
                    stream_done = True
                elif kind == "worker_done":
                    active_workers -= 1
            await asyncio.gather(stream_task, return_exceptions=True)
            await batch.join()
        except GeneratorExit:
            closing = True
            raise
        finally:
            if closing:
                stream_task.cancel()
                batch.cancel_now()
            else:
                if not stream_task.done():
                    stream_task.cancel()
        if stats is not None:
            stats.add(
                reader.tokens_input, reader.tokens_output, reader.cache_read_tokens
            )

        entries = batch.entries
        calls = [entry.call for entry in entries]
        reader_error = next(
            (data for event, data in reader_terminal if event is AgentEvent.ERROR),
            None,
        )
        reader_done = next(
            (data for event, data in reader_terminal if event is AgentEvent.DONE),
            None,
        )

        if reader.outcome is TurnOutcome.FAILED:
            await agent.session_service.persist_failed_turn(reader, group_id, calls)
            await self._flush_tool_messages(entries)
            yield (
                AgentEvent.ERROR,
                reader_error
                or _error_payload("llm_error", reader.error_message or "turn failed"),
            )
            return

        if reader.outcome is TurnOutcome.STOPPED:
            if entries:
                await agent.session_service.persist_assistant_message(
                    reader, calls, group_id
                )
                await self._flush_tool_messages(entries)
            payload = reader_done or _done_payload("stopped", "Stopped by user")
            yield AgentEvent.DONE, payload
            return

        stop_payload = await self._stop_if_aborted()
        if stop_payload and not entries:
            yield AgentEvent.DONE, stop_payload
            return

        requires_input = next(
            (
                entry.terminal_payload
                for entry in entries
                if entry.terminal_payload
                and entry.terminal_payload.get("reason") == "requires_input"
            ),
            None,
        )
        worker_stopped = next(
            (
                entry.terminal_payload
                for entry in entries
                if entry.terminal_payload
                and entry.terminal_payload.get("reason") == "stopped"
            ),
            None,
        )
        terminal = stop_payload or worker_stopped or requires_input
        if terminal is not None and terminal.get("reason") != "requires_input":
            if entries:
                await agent.session_service.persist_assistant_message(
                    reader, calls, group_id
                )
                await self._flush_tool_messages(entries)
            yield AgentEvent.DONE, terminal
            return

        await agent.session_service.persist_assistant_message(reader, calls, group_id)
        await self._flush_tool_messages(entries)
        if requires_input is not None:
            yield AgentEvent.DONE, requires_input
            return
        if not entries:
            yield AgentEvent.DONE, _done_payload("completed", reader.final_content)

    async def _flush_tool_messages(self, entries: list[ToolCallEntry]) -> None:
        """Persist buffered tool results in declaration order.

        Args:
            entries: Completed tool-call entries in model-declared order.
        """
        agent = self._agent
        for entry in entries:
            for record in entry.messages:
                await agent.session.add_message(
                    role="tool",
                    content=record.content,
                    tool_call_id=record.tool_call_id,
                    images=record.images,
                    group_id=record.group_id,
                    error=record.error,
                )

    def _new_invoker(self, agent: TurnContext, turn_count: int) -> ToolInvoker:
        """Build one turn-scoped tool invoker.

        Args:
            agent: Live agent view supplying tools and services.
            turn_count: One-based turn number for diagnostics.

        Returns:
            A configured ToolInvoker.
        """
        llm = agent.llm
        if llm is None:
            raise MissingProviderError("Agent has no LLM provider")
        return ToolInvoker(
            registry=agent.tool_registry,
            session=agent.session,
            approval=agent._approval,
            guardrails=agent._guardrails,
            llm=llm,
            model=agent.config.model,
            provider=agent.effective_provider,
            abort_event=agent._abort_event,
            emit=agent._events.emit,
            emit_approval=agent._emit_approval,
            stop_if_aborted=self._stop_if_aborted,
            turn_count=turn_count,
        )

    async def _start_completion_stream(
        self,
        turn_count: int,
        tool_schemas: list[dict[str, Any]] | None,
        loaded_messages: list | None,
    ) -> AsyncGenerator[ChatStreamEvent, None]:
        """Build provider messages and open one model stream."""
        agent = self._agent
        messages = await agent.messaging.build_messages(loaded_messages=loaded_messages)
        current_session = agent.session.get_current_session()
        session_id = current_session.id if current_session else None
        llm = agent.llm
        if llm is None:
            raise MissingProviderError("Agent has no LLM provider")
        log.info(
            "[Turn %d] Calling model=%s, tools=%d",
            turn_count,
            agent.config.model,
            len(tool_schemas) if tool_schemas else 0,
        )
        # Only a set temperature is passed: providers predating the parameter
        # keep receiving exactly the calls they handled before.
        temperature: float | None = getattr(agent.config, "temperature", None)

        class _TemperatureKwargs(TypedDict, total=False):
            temperature: float

        extra: _TemperatureKwargs = (
            {"temperature": temperature} if temperature is not None else {}
        )
        return llm.chat_stream(
            messages=messages,
            model=agent.config.model,
            tools=tool_schemas,
            abort_event=agent._abort_event,
            session_id=session_id,
            reasoning_effort=agent.config.reasoning_effort,
            **extra,
        )

    async def _stop_if_aborted(self) -> dict[str, Any] | None:
        """Return a done payload when execution should stop."""
        agent = self._agent
        if agent._abort_event.is_set():
            return _done_payload("stopped", "Stopped by user")
        return None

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
        agent = self._agent
        invoker = self._new_invoker(agent, turn_count)
        async for event, data in invoker.run(tool_calls, group_id=group_id):
            yield event, data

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
        agent = self._agent
        if not await agent.session.load_session(session_id):
            raise FileNotFoundError(f"Session {session_id} not found")
        current = agent.session.get_current_session()
        if current is None:
            raise FileNotFoundError(f"Session {session_id} not found")
        llm = agent.llm
        if llm is None:
            raise RuntimeError("Agent has no LLM provider to compact with")
        compactor = agent._compactor
        if compactor is None:
            return {"compacted": False}
        messages = await agent.session.get_messages()
        compactor.force_next = True
        async for _event, _payload in compactor.maybe_compact(
            messages,
            current,
            llm,
            agent._events.emit,
            tools=agent.tool_registry.get_schema()
            if agent.tool_registry.tools
            else None,
        ):
            pass
        return {"compacted": compactor.compacted}

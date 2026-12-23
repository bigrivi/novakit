"""Execution of the tool calls a model asked for.

One tool call goes through abort checks, argument parsing, a behaviour
precheck, an optional approval round-trip, execution under an abort watcher,
post-processing, persistence and event fan-out. Keeping that sequence in its own
object is what lets the turn loop stay a loop. Single-call execution lives in
``novakit.agent.tool_executor``, the approval wait in
``novakit.agent.tool_approval``, and nested-call forwarding in
``novakit.agent.nested_calls``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass

from novakit.agent.nested_calls import NestedCallBridge
from novakit.agent.tool_approval import ToolApprovalGate
from novakit.agent.tool_call import (
    CANCELLED_TOOL_CONTENT,
    REJECTED_TOOL_CONTENT,
    ToolOutcome,
    arguments_of,
    downscale_all,
    has_parsable_arguments,
    id_of,
    name_of,
    parse_tool_arguments,
)
from novakit.agent.tool_executor import ToolCallExecutor
from novakit.agent.tool_guardrails import ToolGuardrails
from novakit.events import AgentEvent, AgentEventFrame, done_payload
from novakit.llm import LLMProvider, ToolCall, ToolResult
from novakit.session.protocol import SessionProtocol
from novakit.tools.approval import ApprovalManager
from novakit.tools.behavior import TurnContext
from novakit.tools.registry import ToolRegistry

log = logging.getLogger(__name__)

__all__ = [
    "CANCELLED_TOOL_CONTENT",
    "REJECTED_TOOL_CONTENT",
    "ToolInvoker",
    "ToolMessageRecord",
    "ToolOutcome",
    "has_parsable_arguments",
    "parse_tool_arguments",
]


@dataclass(frozen=True)
class ToolMessageRecord:
    """One deferred ``role="tool"`` message produced by a tool call.

    Attributes:
        content: Message content shown to the model and UI.
        tool_call_id: Call this message answers.
        group_id: Group shared with the assistant message.
        images: Optional image references produced by the tool.
        error: Failure text recorded on the message, if any.
    """

    content: str
    tool_call_id: str
    group_id: str | None
    images: list[str] | None = None
    error: str | None = None


class ToolInvoker:
    """Runs a turn's tool calls in order and reports why the run ended.

    Every announced tool call ends with a terminal result, error, rejection,
    or cancelled result so the assistant-to-tool pairing stays intact.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        session: SessionProtocol,
        approval: ApprovalManager | None,
        guardrails: ToolGuardrails | None,
        llm: LLMProvider,
        model: str,
        provider: str,
        abort_event: asyncio.Event,
        emit: Callable[..., Awaitable[None]],
        emit_approval: Callable[[dict], Awaitable[None]],
        stop_if_aborted: Callable[[], Awaitable[dict | None]],
        turn_count: int = 0,
        persist: bool = True,
        persist_tool_message: (
            Callable[[ToolMessageRecord], Awaitable[None]] | None
        ) = None,
    ) -> None:
        self._registry = registry
        self._session = session
        self._approval = approval
        self._guardrails = guardrails or ToolGuardrails()
        self._llm = llm
        self._model = model
        self._provider = provider
        self._abort_event = abort_event
        self._emit = emit
        self._emit_approval = emit_approval
        self._stop_if_aborted = stop_if_aborted
        self._turn_count = turn_count
        self._persist = persist
        self._persist_tool_message = persist_tool_message

        self.outcome = ToolOutcome.COMPLETED
        self._executed_ids: set[str] = set()
        # Computed once: tools that make their own model call forward this so
        # the request is shaped like an agent turn.
        tool_schemas = registry.get_schema() if registry.tools else None
        self._nested = NestedCallBridge(emit=emit, make_child=self._make_nested_child)
        self._executor = ToolCallExecutor(
            registry=registry,
            guardrails=self._guardrails,
            session=session,
            llm=llm,
            model=model,
            provider=provider,
            tool_schemas=tool_schemas,
            invoke_nested=self.invoke_nested,
        )

    def fork_for_call(
        self,
        persist_tool_message: Callable[[ToolMessageRecord], Awaitable[None]]
        | None = None,
    ) -> ToolInvoker:
        """Build an isolated invoker for one concurrent tool call.

        The fork shares the registry, session, approval manager, guardrails,
        LLM handles, abort event, and emitters, while keeping its own outcome,
        executed-id set, and nested-call bridge so concurrent calls cannot
        cross-deliver frames or overwrite each other's state.

        Args:
            persist_tool_message: Optional deferred persistence sink for this
                call's tool message.

        Returns:
            A fresh invoker bound to the same turn services.
        """
        return ToolInvoker(
            registry=self._registry,
            session=self._session,
            approval=self._approval,
            guardrails=self._guardrails,
            llm=self._llm,
            model=self._model,
            provider=self._provider,
            abort_event=self._abort_event,
            emit=self._emit,
            emit_approval=self._emit_approval,
            stop_if_aborted=self._stop_if_aborted,
            turn_count=self._turn_count,
            persist=self._persist,
            persist_tool_message=persist_tool_message,
        )

    async def _write_tool_message(
        self,
        *,
        content: str,
        tool_call_id: str,
        group_id: str | None,
        images: list[str] | None = None,
        error: str | None = None,
    ) -> None:
        """Persist one tool message directly or through the deferred sink.

        Args:
            content: Message content shown to the model and UI.
            tool_call_id: Call this message answers.
            group_id: Model-turn group shared with the assistant message.
            images: Optional image references produced by the tool.
            error: Failure text recorded on the message, if any.
        """
        if not self._persist:
            return
        if self._persist_tool_message is not None:
            await self._persist_tool_message(
                ToolMessageRecord(
                    content=content,
                    tool_call_id=tool_call_id,
                    group_id=group_id,
                    images=images,
                    error=error,
                )
            )
            return
        await self._session.add_message(
            role="tool",
            content=content,
            tool_call_id=tool_call_id,
            images=images,
            group_id=group_id,
            error=error,
        )

    def _make_nested_child(self) -> ToolInvoker:
        """Build the unpersisted child invoker used by ``invoke_nested``."""

        async def _noop_emit(event: AgentEvent, data: object = None) -> None:
            return None

        async def _noop_approval(payload: dict) -> None:
            return None

        return ToolInvoker(
            registry=self._registry,
            session=self._session,
            approval=self._approval,
            guardrails=self._guardrails,
            llm=self._llm,
            model=self._model,
            provider=self._provider,
            abort_event=self._abort_event,
            emit=_noop_emit,
            emit_approval=_noop_approval,
            stop_if_aborted=self._stop_if_aborted,
            turn_count=self._turn_count,
            persist=False,
        )

    async def run(
        self,
        tool_calls: list,
        group_id: str | None = None,
        *,
        announce: bool = True,
    ) -> AsyncGenerator[AgentEventFrame, None]:
        """Execute each tool call, yielding call, result, and control events.

        Args:
            tool_calls: Model-requested calls to execute in order.
            group_id: Group shared by the model turn and its results.
            announce: Whether to emit TOOL_CALL here. Streaming callers
                announce the call at argument-completion time and pass False.

        Yields:
            Tool call/result frames plus approval and done frames. Nested
            frames produced by tools via ``turn_context.invoke_nested`` are
            yielded inline while the outer tool runs (never re-emitted).
        """
        current_session = self._session.get_current_session()
        session_id = (
            current_session.id if current_session and current_session.id else ""
        )
        for tool_call in tool_calls:
            async for event in self._announce(
                tool_call, tool_calls, group_id, announce=announce
            ):
                yield event
            if self.outcome is not ToolOutcome.COMPLETED:
                return

            arguments = parse_tool_arguments(arguments_of(tool_call))
            behavior = self._registry.behavior_for(name_of(tool_call))
            turn_context = TurnContext(
                approval_manager=self._approval,
                event_emitter=self._emit_approval,
                session_id=session_id,
            )
            precheck = await behavior.before_execute(arguments, turn_context)

            if not precheck.allowed:
                log.info(
                    "Tool rejected: %s (%s)",
                    name_of(tool_call),
                    precheck.reject_reason,
                )
                # A refusal is a tool answer, not the end of the turn. The
                # reason is written for the model ("use read/grep instead of
                # this shape"), and stopping here left the client with an
                # announced call nobody ever answered: it rendered as still
                # running, and the user got no explanation at all.
                payload = await self._record_rejection(
                    tool_call, group_id, precheck.reject_reason or "Tool rejected"
                )
                await self._emit(AgentEvent.TOOL_RESULT, payload)
                yield AgentEvent.TOOL_RESULT, payload
                continue

            approval_request_id = ""
            if precheck.approval_request:
                gate = ToolApprovalGate(
                    approval=self._approval,
                    emit_approval=self._emit_approval,
                    abort_event=self._abort_event,
                    turn_count=self._turn_count,
                )
                async for event in gate.run(tool_call, precheck.approval_request):
                    yield event
                approval_request_id = gate.request_id
                if gate.rejected:
                    # The tool never ran. Synthesise a tool result carrying the
                    # rejection so the model sees it and can respond instead of
                    # staring at an unanswered tool call -- the mainstream
                    # pattern (OpenAI Agents SDK, LangChain HITL, AI SDK):
                    # reject = skip tool + feed rejection to the model +
                    # continue the loop. Persisting it also keeps the
                    # assistant->tool pairing the provider requires, and
                    # _executed_ids keeps a later persist_cancelled from
                    # writing a second result for the same call.
                    payload = await self._record_rejection(
                        tool_call, group_id, REJECTED_TOOL_CONTENT
                    )
                    await self._emit(AgentEvent.TOOL_RESULT, payload)
                    yield AgentEvent.TOOL_RESULT, payload
                    # Continue: remaining tool calls still run, and the model
                    # gets another turn to respond to the rejection.
                    continue

            # Nested calls made by this tool publish their frames to the
            # drain queue; run() yields them here so stream-only consumers
            # (ChatService / AISDK adapters, which read only the yielded
            # stream) see nested activity live. The bus emit already
            # happened in invoke_nested: yield, never re-emit.
            execution_task = asyncio.create_task(
                self.execute_with_abort(
                    tool_call, arguments, approval_request_id=approval_request_id
                ),
                name=f"tool_exec_{id_of(tool_call)}",
            )
            self._nested.draining = True
            getter: asyncio.Task[AgentEventFrame] | None = None
            closing = False
            try:
                while not execution_task.done():
                    getter = asyncio.create_task(
                        self._nested.queue.get(), name="nested_drain"
                    )
                    done_set, _ = await asyncio.wait(
                        {execution_task, getter},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if getter in done_set:
                        frame = getter.result()
                        getter = None
                        yield frame
                        continue
                    # Execution finished first; drop the getter.
                    getter.cancel()
                    try:
                        await getter
                    except asyncio.CancelledError:
                        log.debug("nested drain getter cancelled", exc_info=True)
                    except Exception:
                        log.debug("nested drain getter failed", exc_info=True)
                    getter = None
                while not self._nested.queue.empty():
                    yield self._nested.queue.get_nowait()
                result = execution_task.result()
            except GeneratorExit:
                # aclose(): cancel only, never await — awaiting here risks
                # re-entering a closing generator. Tasks finish on later
                # ticks; finally below repeats the sync cancellations.
                closing = True
                raise
            finally:
                self._nested.draining = False
                if getter is not None and not getter.done():
                    getter.cancel()
                if not execution_task.done():
                    execution_task.cancel()
                if not closing:
                    if getter is not None and not getter.done():
                        try:
                            await getter
                        except asyncio.CancelledError:
                            log.debug("nested drain getter cancelled", exc_info=True)
                        except Exception:
                            log.debug("nested drain getter failed", exc_info=True)
                    if not execution_task.done():
                        try:
                            await execution_task
                        except asyncio.CancelledError:
                            log.debug("tool execution cancelled", exc_info=True)
                        except Exception:
                            log.debug("tool execution failed", exc_info=True)
                while not self._nested.queue.empty():
                    self._nested.queue.get_nowait()
            if result is None:
                async for event in self.persist_cancelled(tool_calls, group_id):
                    yield event
                self.outcome = ToolOutcome.STOPPED
                yield AgentEvent.DONE, done_payload("stopped", "Stopped by user")
                return

            content, images = behavior.postprocess(result.content)
            if images:
                # A tool can hand back a full-size photo, and this result is
                # replayed on every later turn. Shrink it before it is stored.
                images = await asyncio.to_thread(downscale_all, images)
            tool_call_id = id_of(tool_call)
            await self._write_tool_message(
                content=content,
                tool_call_id=tool_call_id,
                group_id=group_id,
                images=images,
                error=None if result.success else (content or result.error or "error"),
            )
            self._executed_ids.add(tool_call_id)

            payload = {
                "tool": name_of(tool_call),
                "tool_call_id": tool_call_id,
                "result": result,
            }
            await self._emit(AgentEvent.TOOL_RESULT, payload)
            yield AgentEvent.TOOL_RESULT, payload

            if not result.success:
                log.info(
                    f"[Turn {self._turn_count}] Tool failed and will be returned "
                    f"to model context: {name_of(tool_call)}"
                )
                continue
            if result.requires_input:
                log.info(f"[Turn {self._turn_count}] Paused for user input")
                self.outcome = ToolOutcome.NEEDS_INPUT
                yield (
                    AgentEvent.DONE,
                    done_payload("requires_input", "User input required"),
                )
                return

            behavior.on_success(turn_context)

    async def invoke_nested(
        self,
        parent_tool_call_id: str,
        tool_call: ToolCall,
        arguments: dict,
    ) -> ToolResult:
        """Run one nested tool call with the parent's policy chain, unpersisted.

        The child reuses this invoker's registry, session handle, approval
        manager, guardrails, LLM handle, abort chain, and turn count, but is
        built with ``persist=False`` so no nested message reaches the model
        session. TOOL_CALL, TOOL_RESULT, and APPROVAL_* frames are
        forwarded through the parent emitter (exactly once) so nested calls
        stay visible on the stream without entering model context (Code Mode
        host bridge); when called from a tool running under run(), a copy is
        also queued so run() yields the frames to stream-only consumers. The
        child's DONE frame is consumed for result mapping only and never
        forwarded, so a nested turn cannot end the outer turn early.

        Args:
            parent_tool_call_id: Outer tool call hosting this nested call.
            tool_call: Nested call requested by the outer tool.
            arguments: Parsed arguments for the nested tool function.

        Returns:
            The nested tool result. A stopped child maps to a cancelled
            result; a child waiting on user input maps back with
            ``requires_input=True`` and success preserved (the captured
            original result) so the outer turn pauses instead of skipping
            it as a failure.

        Raises:
            ValueError: When the parent or nested call id is empty.
            asyncio.CancelledError: Propagated when the caller cancels the
                nested call mid-flight, after a terminal cancelled result
                has been forwarded (once) when the call was announced but
                has no result yet.
        """
        return await self._nested.invoke_nested(
            parent_tool_call_id, tool_call, arguments
        )

    async def _announce(
        self,
        tool_call: ToolCall,
        all_tool_calls: list,
        group_id: str | None,
        *,
        announce: bool = True,
    ) -> AsyncGenerator[AgentEventFrame, None]:
        """Emit the tool-call event, checking for an abort on either side of it.

        The user can interrupt between the announcement and the execution, and a
        tool call that was announced but never answered would break the
        assistant->tool pairing the provider requires.
        """
        stop_payload = await self._stop_if_aborted()
        if stop_payload:
            async for event in self.persist_cancelled(all_tool_calls, group_id):
                yield event
            self.outcome = ToolOutcome.STOPPED
            yield AgentEvent.DONE, stop_payload
            return

        if announce:
            await self._emit(AgentEvent.TOOL_CALL, tool_call)
            yield AgentEvent.TOOL_CALL, tool_call

        stop_payload = await self._stop_if_aborted()
        if stop_payload:
            async for event in self.persist_cancelled(all_tool_calls, group_id):
                yield event
            self.outcome = ToolOutcome.STOPPED
            yield AgentEvent.DONE, stop_payload

    async def execute_with_abort(
        self,
        tool_call: ToolCall,
        arguments: dict,
        approval_request_id: str = "",
    ) -> ToolResult | None:
        """Run the tool, returning None when the user interrupted it."""
        tool_task = asyncio.create_task(
            self.execute(tool_call, arguments, approval_request_id=approval_request_id),
            name=f"tool_{tool_call.name}",
        )
        abort_task = asyncio.create_task(self._abort_event.wait(), name="abort_watcher")

        try:
            done, _pending = await asyncio.wait(
                [tool_task, abort_task], return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            # Every exit path recycles both watchers: normal completion and
            # abort leave one pending, while a parent CancelledError aborts
            # the wait itself and would otherwise leak both. gather() only
            # collects; the original result or cancellation keeps
            # propagating.
            for watcher in (tool_task, abort_task):
                if not watcher.done():
                    watcher.cancel()
            await asyncio.gather(tool_task, abort_task, return_exceptions=True)

        if abort_task in done:
            log.info("Tool %s aborted", name_of(tool_call))
            return None

        try:
            return tool_task.result()
        except Exception as error:
            return ToolResult(
                success=False, content=f"Tool error: {error}", error=str(error)
            )

    async def execute(
        self,
        tool_call: ToolCall,
        arguments: dict,
        approval_request_id: str = "",
    ) -> ToolResult:
        """Run one tool call and convert failures into a failed result.

        Args:
            tool_call: Call requested by the model.
            arguments: Parsed arguments passed to the tool function.
            approval_request_id: Approval request that authorized the call.

        Returns:
            The tool result, never raising for tool-level failures.
        """
        return await self._executor.execute(
            tool_call, arguments, approval_request_id=approval_request_id
        )

    async def _record_rejection(
        self, tool_call: ToolCall, group_id: str | None, content: str
    ) -> dict:
        """Persist a call that will never run and build its result payload.

        An announced call with no result breaks the assistant->tool pairing the
        provider requires and leaves the client drawing it as still running, so
        every refusal is written back as the tool's own answer.
        """
        tool_call_id = id_of(tool_call)
        await self._write_tool_message(
            content=content,
            tool_call_id=tool_call_id,
            group_id=group_id,
            error=content,
        )
        self._executed_ids.add(tool_call_id)
        return {
            "tool": name_of(tool_call),
            "tool_call_id": tool_call_id,
            "result": ToolResult(
                success=False,
                content=content,
                error=content,
                denied=True,
            ),
        }

    async def persist_cancelled(
        self,
        tool_calls: list,
        group_id: str | None,
    ) -> AsyncGenerator[AgentEventFrame, None]:
        """Write a cancelled result for every declared call that did not run.

        An unanswered tool call breaks the assistant->tool pairing the provider
        requires, and the UI has nothing to show for the call otherwise.
        Each result is also yielded so the stream carries the terminal state.
        """
        for tool_call in tool_calls:
            tool_call_id = id_of(tool_call)
            if tool_call_id in self._executed_ids:
                continue
            result = ToolResult(
                success=False, content=CANCELLED_TOOL_CONTENT, error="cancelled"
            )
            await self._write_tool_message(
                content=result.content,
                tool_call_id=tool_call_id,
                group_id=group_id,
                error=result.content,
            )
            payload = {
                "tool": name_of(tool_call),
                "tool_call_id": tool_call_id,
                "result": result,
            }
            await self._emit(AgentEvent.TOOL_RESULT, payload)
            yield AgentEvent.TOOL_RESULT, payload

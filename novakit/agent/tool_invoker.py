"""Execution of the tool calls a model asked for.

One tool call goes through abort checks, argument parsing, a behaviour
precheck, an optional approval round-trip, execution under an abort watcher,
post-processing, persistence and event fan-out. Keeping that sequence in its own
object is what lets the turn loop stay a loop.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from enum import Enum
from typing import Any

from novakit.agent.tool_guardrails import GuardrailAction, ToolGuardrails
from novakit.events import AgentEvent, AgentEventFrame, done_payload
from novakit.llm import LLMProvider, ToolCall, ToolResult
from novakit.llm.images import downscale_image
from novakit.session.protocol import SessionProtocol
from novakit.tools.approval import ApprovalManager
from novakit.tools.behavior import TurnContext
from novakit.tools.registry import Tool, ToolRegistry

log = logging.getLogger(__name__)

# Upper bound for payload excerpts in logs. Tool arguments and results may
# carry secrets or user text, so they are only ever logged at DEBUG and
# truncated; INFO keeps the tool name, elapsed time, and success flag.
_PREVIEW_CHARS = 200

CANCELLED_TOOL_CONTENT = "Tool call cancelled by user."

# Rejected by the user at the approval prompt. The tool never ran; this is the
# synthetic result the model receives so it can respond to the rejection instead
# of staring at an unanswered tool call. Wording matters: a model that sees a
# bare "rejected" often retries the same call, so the message says not to.
REJECTED_TOOL_CONTENT = (
    "Tool call rejected by user. Do not retry this call; choose another "
    "approach or ask the user."
)


class ToolOutcome(Enum):
    """Why a tool-invocation loop stopped."""

    COMPLETED = "completed"
    STOPPED = "stopped"
    NEEDS_INPUT = "needs_input"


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

        self.outcome = ToolOutcome.COMPLETED
        self._executed_ids: set[str] = set()
        # Computed once: tools that make their own model call forward this so
        # the request is shaped like an agent turn.
        self._tool_schemas = registry.get_schema() if registry.tools else None
        # Bridge for nested frames into run()'s yield stream: invoke_nested
        # emits to the bus and, while a parent execution is draining, queues
        # a copy for run() to yield without re-emitting.
        self._nested_queue: asyncio.Queue[AgentEventFrame] = asyncio.Queue()
        self._draining_nested = False

    async def run(
        self,
        tool_calls: list,
        group_id: str | None = None,
    ) -> AsyncGenerator[AgentEventFrame, None]:
        """Execute each tool call, yielding call, result, and control events.

        Args:
            tool_calls: Model-requested calls to execute in order.
            group_id: Group shared by the model turn and its results.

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
            async for event in self._announce(tool_call, tool_calls, group_id):
                yield event
            if self.outcome is not ToolOutcome.COMPLETED:
                return

            arguments = parse_tool_arguments(_arguments_of(tool_call))
            behavior = self._registry.behavior_for(_name_of(tool_call))
            turn_context = TurnContext(
                approval_manager=self._approval,
                event_emitter=self._emit_approval,
                session_id=session_id,
            )
            precheck = await behavior.before_execute(arguments, turn_context)

            if not precheck.allowed:
                log.info(
                    "Tool rejected: %s (%s)",
                    _name_of(tool_call),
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
            rejected = False
            if precheck.approval_request:
                approval_request_id = precheck.approval_request.get("id", "")
                precheck.approval_request["toolCallId"] = _id_of(tool_call)
                precheck.approval_request["toolName"] = _name_of(tool_call)
                log.info(
                    "[Turn %s] Approval required id=%s command=%s",
                    self._turn_count,
                    approval_request_id,
                    str(precheck.approval_request.get("command", ""))[:200],
                )
                # Fan out to the bus (and, on an Agent, to its approval
                # handler) the same dict the stream carries. Nested runs
                # pass a no-op emitter, so a nested approval still emits
                # exactly once via forwarding.
                await self._emit_approval(precheck.approval_request)
                yield AgentEvent.APPROVAL_REQUIRED, precheck.approval_request
                if self._approval is None:
                    rejected = True
                    log.info(
                        "[Turn %s] Approval denied because no manager is configured",
                        self._turn_count,
                    )
                    yield (
                        AgentEvent.APPROVAL_RESULT,
                        {"id": approval_request_id, "approved": False},
                    )
                else:
                    async for approved in self._approval.wait_with_heartbeat(
                        approval_request_id, abort_event=self._abort_event
                    ):
                        if approved is None:
                            yield AgentEvent.APPROVAL_HEARTBEAT, None
                            continue
                        if not approved:
                            rejected = True
                            log.info(
                                "[Turn %s] Approval denied id=%s",
                                self._turn_count,
                                approval_request_id,
                            )
                            # Retract the request so a resumed/replayed stream cannot
                            # re-show a dialog for an approval that is already answered.
                            yield (
                                AgentEvent.APPROVAL_RESULT,
                                {"id": approval_request_id, "approved": False},
                            )
                            break

                if rejected:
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
                name=f"tool_exec_{_id_of(tool_call)}",
            )
            self._draining_nested = True
            getter: asyncio.Task[AgentEventFrame] | None = None
            closing = False
            try:
                while not execution_task.done():
                    getter = asyncio.create_task(
                        self._nested_queue.get(), name="nested_drain"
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
                while not self._nested_queue.empty():
                    yield self._nested_queue.get_nowait()
                result = execution_task.result()
            except GeneratorExit:
                # aclose(): cancel only, never await — awaiting here risks
                # re-entering a closing generator. Tasks finish on later
                # ticks; finally below repeats the sync cancellations.
                closing = True
                raise
            finally:
                self._draining_nested = False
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
                while not self._nested_queue.empty():
                    self._nested_queue.get_nowait()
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
                images = await asyncio.to_thread(_downscale_all, images)
            tool_call_id = _id_of(tool_call)
            if self._persist:
                await self._session.add_message(
                    role="tool",
                    content=content,
                    tool_call_id=tool_call_id,
                    images=images,
                    group_id=group_id,
                    error=None
                    if result.success
                    else (content or result.error or "error"),
                )
            self._executed_ids.add(tool_call_id)

            payload = {
                "tool": _name_of(tool_call),
                "tool_call_id": tool_call_id,
                "result": result,
            }
            await self._emit(AgentEvent.TOOL_RESULT, payload)
            yield AgentEvent.TOOL_RESULT, payload

            if not result.success:
                log.info(
                    f"[Turn {self._turn_count}] Tool failed and will be returned "
                    f"to model context: {_name_of(tool_call)}"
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
        if not parent_tool_call_id:
            raise ValueError("parent_tool_call_id must be non-empty")
        nested_id = _id_of(tool_call)
        if not nested_id:
            raise ValueError("tool_call.id must be non-empty")

        async def _noop_emit(event: AgentEvent, data: object = None) -> None:
            return None

        async def _noop_approval(payload: dict) -> None:
            return None

        child = ToolInvoker(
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
        effective = ToolCall(
            id=nested_id,
            name=_name_of(tool_call),
            arguments=json.dumps(arguments),
        )
        captured: ToolResult | None = None
        announced = False
        try:
            async for event, data in child.run([effective]):
                if event is AgentEvent.DONE:
                    # Consumed for mapping only: forwarding it would end the
                    # outer turn early.
                    if isinstance(data, dict):
                        if data.get("reason") == "stopped":
                            return ToolResult(
                                success=False,
                                content=CANCELLED_TOOL_CONTENT,
                                error="cancelled",
                            )
                        if data.get("reason") == "requires_input":
                            # Preserve success: the outer run checks
                            # ``not result.success`` before
                            # ``requires_input``, so a failed result here
                            # would be skipped instead of pausing the turn.
                            if captured is not None and captured.requires_input:
                                return captured
                            return ToolResult(
                                success=True,
                                content="Nested tool call requires user input.",
                                requires_input=True,
                            )
                    continue
                if event in (
                    AgentEvent.TOOL_CALL,
                    AgentEvent.TOOL_RESULT,
                    AgentEvent.APPROVAL_REQUIRED,
                    AgentEvent.APPROVAL_HEARTBEAT,
                    AgentEvent.APPROVAL_RESULT,
                ):
                    await self._forward_nested(event, data)
                if event is AgentEvent.TOOL_CALL:
                    announced = True
                if event is AgentEvent.TOOL_RESULT:
                    result = data.get("result") if isinstance(data, dict) else None
                    if isinstance(result, ToolResult):
                        captured = result
        except asyncio.CancelledError:
            # Cancelled mid-flight after the announcement but before any
            # terminal frame: fill the gap so the announced call is not left
            # running, then never swallow. Unannounced calls get no orphan
            # result.
            if announced and captured is None:
                payload = {
                    "tool": _name_of(tool_call),
                    "tool_call_id": nested_id,
                    "result": ToolResult(
                        success=False,
                        content=CANCELLED_TOOL_CONTENT,
                        error="cancelled",
                    ),
                }
                await self._forward_nested(AgentEvent.TOOL_RESULT, payload)
            raise
        if captured is not None:
            return captured
        if child.outcome is ToolOutcome.STOPPED:
            return ToolResult(
                success=False, content=CANCELLED_TOOL_CONTENT, error="cancelled"
            )
        if child.outcome is ToolOutcome.NEEDS_INPUT:
            if captured is not None and captured.requires_input:
                return captured
            return ToolResult(
                success=True,
                content="Nested tool call requires user input.",
                requires_input=True,
            )
        return ToolResult(success=False, content="Nested tool call produced no result.")

    async def _forward_nested(self, event: AgentEvent, data: object = None) -> None:
        """Queue a nested frame for run(), then emit it once on the bus.

        Queue-first keeps stream-only consumers ahead of slow EventBus
        handlers; the bus emit still happens exactly once per frame.
        Direct invoke_nested calls (no enclosing run) emit only.
        """
        if self._draining_nested:
            self._nested_queue.put_nowait((event, data))
        await self._emit(event, data)

    async def _announce(
        self,
        tool_call: ToolCall,
        all_tool_calls: list,
        group_id: str | None,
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
            log.info("Tool %s aborted", _name_of(tool_call))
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
        tool_name = _name_of(tool_call)
        log.info("Executing tool: %s", tool_name)
        registered_tool = self._registry.get(tool_call.name)
        if not registered_tool:
            log.warning("Tool not found: %s", tool_call.name)
            return ToolResult(success=False, content=f"Unknown tool: {tool_call.name}")
        required = registered_tool.params_schema.get("required", []) or []
        missing = [name for name in required if name not in arguments]
        if missing:
            message = f"Missing required argument(s): {', '.join(missing)}"
            log.warning("Tool %s missing arguments: %s", tool_name, message)
            self._guardrails.observe(tool_name, arguments, False)
            return ToolResult(success=False, content=message, error=message)
        try:
            log.debug(
                "Tool %s arguments: %s", tool_name, _truncate(arguments, _PREVIEW_CHARS)
            )
            self._inject_implicit_arguments(
                registered_tool, arguments, _id_of(tool_call)
            )
            self._drop_unknown_arguments(registered_tool, arguments)
            started = time.monotonic()

            async def _call() -> object:
                func = registered_tool.func
                if inspect.iscoroutinefunction(func):
                    return await func(**arguments)
                raw = await asyncio.to_thread(func, **arguments)
                if inspect.isawaitable(raw):
                    return await raw
                return raw

            timeout = registered_tool.timeout_seconds
            try:
                if timeout is not None:
                    raw_result = await asyncio.wait_for(_call(), timeout)
                else:
                    raw_result = await _call()
            except TimeoutError:
                message = f"Tool timed out after {timeout}s"
                log.warning("Tool %s timed out after %ss", tool_name, timeout)
                self._guardrails.observe(tool_name, arguments, False)
                return ToolResult(success=False, content=message, error=message)
            result = _normalize_tool_result(raw_result)
            elapsed = time.monotonic() - started
            log.debug(
                "Tool %s result: %s",
                tool_name,
                _truncate(result.content if result.content else "empty"),
            )
            log.info(
                "Tool %s finished success=%s elapsed=%.3fs",
                tool_name,
                result.success,
                elapsed,
            )
            if (
                self._guardrails.observe(tool_name, arguments, result.success)
                == GuardrailAction.HALT
            ):
                log.warning(
                    "Guardrails halted tool loop after %s with %s",
                    tool_name,
                    _truncate(arguments, _PREVIEW_CHARS),
                )
                return ToolResult(
                    success=False,
                    content="You seem to be repeating the same action. Try a different approach.",
                )
            return result
        except asyncio.CancelledError:
            raise
        except Exception as error:
            log.error("Tool %s error: %s", tool_name, error)
            self._guardrails.observe(tool_name, {}, False)
            return ToolResult(
                success=False, content=f"Tool error: {error}", error=str(error)
            )

    def _drop_unknown_arguments(self, registered_tool: Tool, arguments: dict) -> None:
        """Drop model-supplied arguments the function cannot accept.

        Functions with ``**kwargs`` keep everything; otherwise anything
        outside the signature (minus the runtime-injected names, which are
        already in the signature) is ignored instead of raising TypeError.
        """
        try:
            params = inspect.signature(registered_tool.func).parameters
        except (TypeError, ValueError):
            return
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return
        unknown = [key for key in arguments if key not in params]
        for key in unknown:
            del arguments[key]
        if unknown:
            log.debug(
                "Tool %s ignoring unknown arguments: %s",
                registered_tool.name,
                ",".join(unknown),
            )

    def _inject_implicit_arguments(
        self, registered_tool: Tool, arguments: dict, tool_call_id: str = ""
    ) -> None:
        """Fill parameters the model is not asked to provide."""
        tool_parameters = inspect.signature(registered_tool.func).parameters
        if "turn_context" in tool_parameters:
            from novakit.tools.context import ToolContext

            current_session = self._session.get_current_session()
            session_id = (
                current_session.id
                if current_session is not None and current_session.id
                else ""
            )
            arguments["turn_context"] = ToolContext(
                llm=self._llm,
                model=self._model,
                provider=self._provider,
                tool_schemas=self._tool_schemas,
                invoke_nested=self.invoke_nested,
                tool_call_id=tool_call_id,
                session_id=session_id,
            )
        if "session_id" in tool_parameters:
            current_session = self._session.get_current_session()
            if current_session is not None and current_session.id:
                arguments["session_id"] = current_session.id

    async def _record_rejection(
        self, tool_call: ToolCall, group_id: str | None, content: str
    ) -> dict:
        """Persist a call that will never run and build its result payload.

        An announced call with no result breaks the assistant->tool pairing the
        provider requires and leaves the client drawing it as still running, so
        every refusal is written back as the tool's own answer.
        """
        tool_call_id = _id_of(tool_call)
        if self._persist:
            await self._session.add_message(
                role="tool",
                content=content,
                tool_call_id=tool_call_id,
                group_id=group_id,
                error=content,
            )
        self._executed_ids.add(tool_call_id)
        return {
            "tool": _name_of(tool_call),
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
            tool_call_id = _id_of(tool_call)
            if tool_call_id in self._executed_ids:
                continue
            result = ToolResult(
                success=False, content=CANCELLED_TOOL_CONTENT, error="cancelled"
            )
            if self._persist:
                await self._session.add_message(
                    role="tool",
                    content=result.content,
                    tool_call_id=tool_call_id,
                    group_id=group_id,
                    error=result.content,
                )
            payload = {
                "tool": _name_of(tool_call),
                "tool_call_id": tool_call_id,
                "result": result,
            }
            await self._emit(AgentEvent.TOOL_RESULT, payload)
            yield AgentEvent.TOOL_RESULT, payload


def parse_tool_arguments(arguments_text: str | dict[str, Any]) -> dict:
    """Parse raw tool arguments into a dict.

    Args:
        arguments_text: JSON argument text or an already parsed dict.

    Returns:
        Parsed argument dict.

    Raises:
        ValueError: When the text is not valid JSON.
    """
    if isinstance(arguments_text, dict):
        return arguments_text
    try:
        return json.loads(arguments_text)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in tool call arguments: {arguments_text!r}\n"
            f"Parse error: {error}"
        ) from error


def has_parsable_arguments(tool_call: ToolCall) -> bool:
    """Whether a tool call can be executed at all.

    A model that streams malformed JSON would otherwise take the whole turn down
    with a parse error, so such calls are dropped before execution starts.
    """
    arguments_text = _arguments_of(tool_call)
    if not isinstance(arguments_text, str):
        return True
    try:
        json.loads(arguments_text)
        return True
    except json.JSONDecodeError:
        return False


def _normalize_tool_result(raw: object) -> ToolResult:
    """Coerce a tool return value into a ToolResult."""
    if isinstance(raw, ToolResult):
        return raw
    if isinstance(raw, str):
        return ToolResult(content=raw)
    if raw is None:
        return ToolResult(content="")
    if isinstance(raw, (dict, list)):
        return ToolResult(content=json.dumps(raw, ensure_ascii=False, default=str))
    return ToolResult(content=str(raw))


def _truncate(value: object, limit: int = _PREVIEW_CHARS) -> str:
    """Render at most ``limit`` characters of a payload for a log line."""
    text = value if isinstance(value, str) else repr(value)
    if len(text) > limit:
        return text[:limit] + "..."
    return text


def _name_of(tool_call: ToolCall) -> str:
    return tool_call.name if hasattr(tool_call, "name") else str(tool_call)


def _id_of(tool_call: ToolCall) -> str:
    return tool_call.id if hasattr(tool_call, "id") else str(tool_call)


def _downscale_all(refs: list[str]) -> list[str]:
    """Downscale every image a tool returned, keeping the order."""
    return [downscale_image(ref) for ref in refs]


def _arguments_of(tool_call: ToolCall) -> str | dict[str, Any]:
    return tool_call.arguments if hasattr(tool_call, "arguments") else "{}"

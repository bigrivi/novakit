"""Concurrent execution of complete tool calls while a model stream continues."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from novakit.agent.tool_call import CANCELLED_TOOL_CONTENT, id_of, name_of
from novakit.agent.tool_invoker import ToolInvoker, ToolMessageRecord
from novakit.events import AgentEvent
from novakit.llm import ToolCall, ToolResult

log = logging.getLogger(__name__)

__all__ = ["StreamingToolBatch", "ToolCallEntry"]


@dataclass
class ToolCallEntry:
    """One announced tool call and the persistence it produced.

    Args:
        call: Complete call the model emitted.
        concurrent_safe: Whether the tool may overlap other calls.
        messages: Deferred ``role="tool"`` message fields produced by the call.
        terminal_payload: A ``DONE`` payload when the call stopped the turn,
            such as an abort or ``requires_input``.
    """

    call: ToolCall
    concurrent_safe: bool = True
    messages: list[ToolMessageRecord] = field(default_factory=list)
    invoker: ToolInvoker = field(init=False)
    terminal_payload: dict[str, Any] | None = None


class _ToolGate:
    """Reader/writer gate letting non-concurrent-safe tools run alone."""

    def __init__(self) -> None:
        self._cond = asyncio.Condition()
        self._active = 0
        self._writer = False
        self._waiting_writers = 0

    async def enter(self, exclusive: bool) -> None:
        async with self._cond:
            if exclusive:
                self._waiting_writers += 1
                try:
                    while self._writer or self._active > 0:
                        await self._cond.wait()
                finally:
                    self._waiting_writers -= 1
                self._writer = True
            else:
                while self._writer or self._waiting_writers > 0:
                    await self._cond.wait()
                self._active += 1

    async def exit(self, exclusive: bool) -> None:
        async with self._cond:
            if exclusive:
                self._writer = False
            else:
                self._active -= 1
            self._cond.notify_all()


class StreamingToolBatch:
    """Run streamed tool calls as they complete, keeping declaration order.

    Each call gets an isolated :class:`ToolInvoker` fork so concurrent calls
    have independent outcomes and nested-call bridges. Tool messages are
    buffered in ``ToolCallEntry.messages`` and persisted by the turn runner
    after the assistant message, preserving history order.
    """

    def __init__(
        self,
        template: ToolInvoker,
        group_id: str | None,
        enqueue: Callable[[tuple[str, Any]], Awaitable[None]],
        emit_bus: Callable[[AgentEvent, Any], Awaitable[None]],
        *,
        turn_count: int = 0,
        max_concurrency: int | None = None,
    ) -> None:
        """Bind shared turn services and the output queue sink.

        Args:
            template: Invoker whose services are forked per call.
            group_id: Shared group id for this model response and its tools.
            enqueue: Queue sink accepting ``(kind, payload)`` markers.
            emit_bus: Event-bus emitter used for synthesized failures.
            turn_count: Turn number used in diagnostics.
            max_concurrency: Upper bound on simultaneously executing calls,
                or None when unbounded. ``1`` serializes every call.
        """
        self._template = template
        self._group_id = group_id
        self._enqueue = enqueue
        self._emit_bus = emit_bus
        self._turn_count = turn_count
        self._slots = (
            asyncio.Semaphore(max_concurrency) if max_concurrency is not None else None
        )
        self.entries: list[ToolCallEntry] = []
        self._tasks: set[asyncio.Task[None]] = set()
        self._gate = _ToolGate()
        self.pending = 0
        self.stop_requested = False

    async def start(self, tool_call: ToolCall, *, concurrent_safe: bool = True) -> None:
        """Start one already-announced call on its own task.

        Args:
            tool_call: Validated, normalized complete call.
            concurrent_safe: False when the tool must run without overlap.
        """
        entry = ToolCallEntry(call=tool_call, concurrent_safe=concurrent_safe)

        async def persist_message(record: ToolMessageRecord) -> None:
            entry.messages.append(record)

        entry.invoker = self._template.fork_for_call(persist_message)
        self.entries.append(entry)
        self.pending += 1
        task = asyncio.create_task(
            self._run_entry(entry), name=f"tool_stream_{id_of(tool_call)}"
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _run_entry(self, entry: ToolCallEntry) -> None:
        """Execute one call and forward its frames to the turn queue.

        Args:
            entry: Call entry whose invoker was forked for this task.
        """
        exclusive = not entry.concurrent_safe
        acquired = False
        slot_acquired = False
        try:
            if self._slots is not None:
                await self._slots.acquire()
                slot_acquired = True
            await self._gate.enter(exclusive)
            acquired = True
            if self.stop_requested:
                # A sibling already stopped this response (abort or
                # requires_input) while this call waited for its slot/gate.
                # It was announced, so it still owes a terminal result, but
                # it must not execute.
                await self._synthesize_cancelled(entry)
                return
            async for event, data in entry.invoker.run(
                [entry.call], self._group_id, announce=False
            ):
                if event is AgentEvent.DONE:
                    if isinstance(data, dict):
                        entry.terminal_payload = {
                            **data,
                            "content": data.get("content", ""),
                        }
                        if data.get("reason") in ("stopped", "requires_input"):
                            self.stop_requested = True
                    continue
                await self._enqueue(("frame", (event, data)))
        except asyncio.CancelledError:
            raise
        except Exception as error:
            log.exception(
                "[Turn %s] Tool worker failed for %s",
                self._turn_count,
                name_of(entry.call),
            )
            await self._synthesize_failure(entry, error)
        finally:
            if acquired:
                try:
                    await asyncio.shield(self._gate.exit(exclusive))
                except asyncio.CancelledError:
                    pass
            if slot_acquired and self._slots is not None:
                self._slots.release()
            self.pending -= 1
            await self._enqueue(("worker_done", entry))

    async def _synthesize_failure(self, entry: ToolCallEntry, error: Exception) -> None:
        """Turn an unexpected worker failure into a terminal tool result.

        Args:
            entry: Call that failed before the invoker emitted a result.
            error: Exception raised by the worker.
        """
        if entry.messages:
            return
        content = f"Tool error: {error}"
        await self._synthesize_result(
            entry,
            ToolResult(success=False, content=content, error=str(error)),
            error_text=content,
        )

    async def _synthesize_cancelled(self, entry: ToolCallEntry) -> None:
        """Answer a call that was announced but never started.

        Args:
            entry: Call stopped before execution by a sibling's terminal
                outcome (abort or ``requires_input``).
        """
        if entry.messages:
            return
        await self._synthesize_result(
            entry,
            ToolResult(
                success=False, content=CANCELLED_TOOL_CONTENT, error="cancelled"
            ),
            error_text=CANCELLED_TOOL_CONTENT,
        )

    async def _synthesize_result(
        self, entry: ToolCallEntry, result: ToolResult, *, error_text: str
    ) -> None:
        """Buffer one synthesized terminal result and emit its frame.

        Args:
            entry: Call being answered without running.
            result: Terminal result the model and client will see.
            error_text: Error text stored on the tool message.
        """
        tool_call_id = id_of(entry.call)
        entry.messages.append(
            ToolMessageRecord(
                content=result.content,
                tool_call_id=tool_call_id,
                group_id=self._group_id,
                error=error_text,
            )
        )
        payload = {
            "tool": name_of(entry.call),
            "tool_call_id": tool_call_id,
            "result": result,
        }
        await self._emit_bus(AgentEvent.TOOL_RESULT, payload)
        await self._enqueue(("frame", (AgentEvent.TOOL_RESULT, payload)))

    def cancel_now(self) -> None:
        """Cancel unfinished workers without awaiting, for generator teardown."""
        for task in self._tasks:
            if not task.done():
                task.cancel()

    async def join(self) -> None:
        """Wait for every worker task to finish."""
        tasks = list(self._tasks)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

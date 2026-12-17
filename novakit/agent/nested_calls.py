"""Forward nested tool-call frames into an enclosing ``run()`` stream."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import Protocol

from novakit.agent.tool_call import (
    CANCELLED_TOOL_CONTENT,
    ToolOutcome,
    id_of,
    name_of,
)
from novakit.events import AgentEvent, AgentEventFrame
from novakit.llm import ToolCall, ToolResult


class NestedInvoker(Protocol):
    """What :class:`NestedCallBridge` needs from a child invoker."""

    outcome: ToolOutcome

    def run(
        self, tool_calls: list, group_id: str | None = None
    ) -> AsyncGenerator[AgentEventFrame, None]:
        """Execute calls and yield their frames."""
        ...


class NestedCallBridge:
    """Queue nested frames for the parent run and emit them once on the bus."""

    def __init__(
        self,
        *,
        emit: Callable[..., Awaitable[None]],
        make_child: Callable[[], NestedInvoker],
    ) -> None:
        """Bind the parent emitter and child factory.

        Args:
            emit: Parent bus emitter used to forward nested frames.
            make_child: Builds the unpersisted child invoker for one call.
        """
        self._emit = emit
        self._make_child = make_child
        # Bridge for nested frames into run()'s yield stream: invoke_nested
        # emits to the bus and, while a parent execution is draining, queues
        # a copy for run() to yield without re-emitting.
        self.queue: asyncio.Queue[AgentEventFrame] = asyncio.Queue()
        self.draining = False

    async def forward(self, event: AgentEvent, data: object = None) -> None:
        """Queue a nested frame for run(), then emit it once on the bus.

        Queue-first keeps stream-only consumers ahead of slow EventBus
        handlers; the bus emit still happens exactly once per frame.
        Direct invoke_nested calls (no enclosing run) emit only.
        """
        if self.draining:
            self.queue.put_nowait((event, data))
        await self._emit(event, data)

    async def invoke_nested(
        self,
        parent_tool_call_id: str,
        tool_call: ToolCall,
        arguments: dict,
    ) -> ToolResult:
        """Run one nested tool call with the parent's policy chain, unpersisted.

        The child reuses the parent's registry, session handle, approval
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
        nested_id = id_of(tool_call)
        if not nested_id:
            raise ValueError("tool_call.id must be non-empty")

        child = self._make_child()
        effective = ToolCall(
            id=nested_id,
            name=name_of(tool_call),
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
                    await self.forward(event, data)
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
                    "tool": name_of(tool_call),
                    "tool_call_id": nested_id,
                    "result": ToolResult(
                        success=False,
                        content=CANCELLED_TOOL_CONTENT,
                        error="cancelled",
                    ),
                }
                await self.forward(AgentEvent.TOOL_RESULT, payload)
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

"""Programmatic approval fan-out behind ``Agent._emit_approval``.

Pure move from ``novakit.agent.core``: :class:`ApprovalDispatcher` owns the
``APPROVAL_REQUIRED`` emit, the programmatic handler task, and that task's
lifetime. It knows nothing about sessions, turns, or tools. The manager and
handler arrive as call arguments, never as stored fields, so post-construction
reassignment of ``agent._approval`` / ``agent._approval_handler`` needs no
sync step: the agent simply passes its live values on each call.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from novakit.events import AgentEvent, EventBus
from novakit.tools.approval import ApprovalManager, ApprovalRequest

log = logging.getLogger(__name__)


class ApprovalDispatcher:
    """Emit approval requests and settle programmatic handler verdicts."""

    def __init__(self, *, events: EventBus) -> None:
        """Bind the event bus; approval state is passed in per call.

        Args:
            events: Bus carrying the ``APPROVAL_REQUIRED`` emit.
        """
        self._events = events
        self._approval_tasks: set[asyncio.Task[None]] = set()

    def resolve_approval(
        self,
        approval_request_id: str,
        approved: bool,
        remember: bool = False,
        *,
        approval: ApprovalManager | None,
    ) -> bool:
        """Resolve a pending approval when the host supplied a manager.

        Args:
            approval_request_id: Identifier returned in the approval event.
            approved: Whether the action is allowed.
            remember: Whether the manager should remember the decision.
            approval: Live manager from the owning agent, may be None.

        Returns:
            True when a pending request was found and resolved.
        """
        if approval is None:
            return False
        return approval.resolve(approval_request_id, approved, remember)

    async def emit_approval(
        self,
        data: dict,
        *,
        approval: ApprovalManager | None,
        handler: Callable[[ApprovalRequest], Awaitable[bool]] | None,
    ) -> None:
        """Emit an approval request, then schedule the programmatic handler.

        The event payload stays the original dict, so UI subscribers see
        exactly what the stream carries. When a handler is set (and an
        approval manager exists to resolve against), the handler runs as a
        background task: it receives an :class:`ApprovalRequest` and its
        verdict resolves the request. A handler racing a manual
        :meth:`resolve_approval` settles first-wins (a late resolve is a
        harmless no-op: the manager discards answered requests). Handler
        errors fail closed (deny) and never reach the event loop. Tasks are
        held in ``_approval_tasks`` until done so they are not
        garbage-collected mid-flight.

        Args:
            data: Raw approval payload built by the tool behavior.
            approval: Live manager from the owning agent, may be None.
            handler: Programmatic verdict callback, if any.
        """
        await self._events.emit(AgentEvent.APPROVAL_REQUIRED, data)
        if handler is None or approval is None:
            return
        try:
            request = ApprovalRequest.from_dict(data)
        except ValueError:
            log.error("approval payload has no request id; skipping handler")
            return
        task = asyncio.create_task(
            self.run_approval_handler(handler, request, approval=approval),
            name=f"approval_{request.id}",
        )
        self._approval_tasks.add(task)
        task.add_done_callback(self._approval_tasks.discard)

    async def run_approval_handler(
        self,
        handler: Callable[[ApprovalRequest], Awaitable[bool]],
        request: ApprovalRequest,
        *,
        approval: ApprovalManager | None,
    ) -> None:
        """Await one approval handler and resolve its request fail-closed.

        Args:
            handler: Programmatic verdict callback from ``AgentOptions``.
            request: Typed request the handler decides on.
            approval: Live manager from the owning agent, may be None.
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
            self.resolve_approval(request.id, bool(approved), approval=approval)
        except Exception:
            log.error(
                "approval resolve failed for request %s",
                request.id,
                exc_info=True,
            )


__all__ = ["ApprovalDispatcher"]

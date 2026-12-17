"""Approval round-trip for one tool call."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable

from novakit.agent.tool_call import id_of, name_of
from novakit.events import AgentEvent, AgentEventFrame
from novakit.llm import ToolCall
from novakit.tools.approval import ApprovalManager

log = logging.getLogger(__name__)


class ToolApprovalGate:
    """Emit approval frames for one tool call and record the verdict."""

    def __init__(
        self,
        *,
        approval: ApprovalManager | None,
        emit_approval: Callable[[dict], Awaitable[None]],
        abort_event: asyncio.Event,
        turn_count: int,
    ) -> None:
        """Bind the approval manager and stream emitters.

        Args:
            approval: Manager waiting for a verdict, may be None.
            emit_approval: Bus fan-out for the approval request payload.
            abort_event: Event cancelling the heartbeat wait.
            turn_count: Turn number used in log lines.
        """
        self._approval = approval
        self._emit_approval = emit_approval
        self._abort_event = abort_event
        self._turn_count = turn_count
        self.request_id = ""
        self.rejected = False

    async def run(
        self, tool_call: ToolCall, request: dict
    ) -> AsyncGenerator[AgentEventFrame, None]:
        """Emit the approval request, wait for a verdict, yield its frames.

        Args:
            tool_call: Call waiting on approval.
            request: Approval request dict built by the tool behavior.

        Yields:
            Approval required, heartbeat, and rejected-result frames.
        """
        self.request_id = request.get("id", "")
        request["toolCallId"] = id_of(tool_call)
        request["toolName"] = name_of(tool_call)
        log.info(
            "[Turn %s] Approval required id=%s command=%s",
            self._turn_count,
            self.request_id,
            str(request.get("command", ""))[:200],
        )
        # Fan out to the bus (and, on an Agent, to its approval handler) the
        # same dict the stream carries. Nested runs pass a no-op emitter, so a
        # nested approval still emits exactly once via forwarding.
        await self._emit_approval(request)
        yield AgentEvent.APPROVAL_REQUIRED, request
        if self._approval is None:
            self.rejected = True
            log.info(
                "[Turn %s] Approval denied because no manager is configured",
                self._turn_count,
            )
            yield (
                AgentEvent.APPROVAL_RESULT,
                {"id": self.request_id, "approved": False},
            )
            return
        async for approved in self._approval.wait_with_heartbeat(
            self.request_id, abort_event=self._abort_event
        ):
            if approved is None:
                yield AgentEvent.APPROVAL_HEARTBEAT, None
                continue
            if not approved:
                self.rejected = True
                log.info(
                    "[Turn %s] Approval denied id=%s",
                    self._turn_count,
                    self.request_id,
                )
                # Retract the request so a resumed/replayed stream cannot
                # re-show a dialog for an approval that is already answered.
                yield (
                    AgentEvent.APPROVAL_RESULT,
                    {"id": self.request_id, "approved": False},
                )
                break

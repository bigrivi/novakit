"""Host-provided capabilities used by the core agent loop."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol

from novakit.events import AgentEventFrame
from novakit.llm import LLMProvider
from novakit.session.models import SessionContext
from novakit.tools.approval import ApprovalManager

BeginTurn = Callable[..., object | Awaitable[object]]


@dataclass(frozen=True)
class InjectedMessage:
    """One user message a host wants delivered into a running request.

    Attributes:
        content: Model-facing text of the injected message.
        display_text: Transcript text when it differs from content.
        images: Image references attached to the message, if any.
    """

    content: str
    display_text: str | None = None
    images: list[str] | None = None


PollInbox = Callable[[str], Awaitable[list[InjectedMessage]]]


class Compactor(Protocol):
    """Compaction behavior required by the core turn loop.

    Hosts inject this to shorten history without touching the database;
    the compactor never receives host database access.
    """

    @property
    def compacted(self) -> bool:
        """Whether any compaction has run for the active session."""
        ...

    force_next: bool

    def maybe_compact(
        self,
        messages: list,
        session: SessionContext | dict | None,
        llm: LLMProvider,
        emit: Callable[..., Awaitable[None]],
        tools: list[dict] | None = None,
    ) -> AsyncGenerator[AgentEventFrame, None]:
        """Compact history when needed, yielding compaction events.

        Args:
            messages: Current history under consideration.
            session: Active session context, if any.
            llm: Provider used for summarization.
            emit: Callback used to fan out compaction events.
            tools: Tool schemas available to the summarization call.

        Yields:
            Compaction and context-update event frames.
        """
        ...


@dataclass(frozen=True)
class AgentPorts:
    """Optional host capabilities for an otherwise in-memory agent.

    Attributes:
        compactor: History compactor, if the host provides one.
        approval: Approval manager for dangerous tool calls, if any.
        begin_turn: Hook invoked when a turn begins, if any.
        poll_inbox: Hook returning pending user messages to steer a
            running request, if any. Checked when a turn completes; any
            returned messages continue the loop instead of ending it.
        max_tool_concurrency: Upper bound on tool calls executing at once
            within one model response, or None for no bound. ``1``
            serializes every call. Per-tool exclusion still applies on top:
            a tool whose ``concurrent_safe`` flag is False runs alone
            regardless of this bound.
    """

    compactor: Compactor | None = None
    approval: ApprovalManager | None = None
    begin_turn: BeginTurn | None = None
    poll_inbox: PollInbox | None = None
    max_tool_concurrency: int | None = None


__all__ = ["AgentPorts", "BeginTurn", "Compactor", "InjectedMessage", "PollInbox"]

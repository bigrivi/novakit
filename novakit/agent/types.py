"""Shared agent data shapes behind :class:`Agent <novakit.agent.core.Agent>`.

Pure move from ``novakit.agent.core``: option graphs, the prepared-request
value, and the no-op turn hook live here so ``core`` keeps only behavior.
``novakit.agent.core`` re-exports every name unchanged.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from novakit.agent.config import CoreConfig
from novakit.agent.ports import AgentPorts, BeginTurn, Compactor, PollInbox
from novakit.agent.session import AgentSession, BackgroundHooks
from novakit.agent.state import TurnState
from novakit.constants import DEFAULT_AGENT_KEY
from novakit.events import EventBus
from novakit.llm import LLMProvider
from novakit.session.models import (
    Message,
    SessionContext,
)
from novakit.session.protocol import SessionProtocol
from novakit.tools.approval import (
    ApprovalManager,
    ApprovalRequest,
)
from novakit.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from novakit.agent.core import Agent
    from novakit.agent.tool_guardrails import ToolGuardrails
    from novakit.compaction.config import CompactionConfig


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
    # Upper bound on concurrently executing tool calls in one response;
    # trailing with a default so positional construction keeps working.
    # None means unbounded; 1 serializes every call.
    max_tool_concurrency: int | None = None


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


__all__ = [
    "AgentOptions",
    "AgentRuntimeDependencies",
    "ChatOptions",
    "PreparedRequest",
]

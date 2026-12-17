"""Typed view over agent event frames.

``Agent.chat_stream`` yields ``(AgentEvent, data)`` tuples whose payload shape
varies per event (plain strings, ``dict`` payloads, ``llm`` chunk objects).
This module maps each frame to a frozen dataclass so hosts can match on types
instead of reimplementing the per-event unpacking. Use :func:`map_frame` for
one frame, or :meth:`Agent.stream <novakit.agent.core.Agent.stream>` to
consume a whole request as typed events.

Frames in :data:`LIFECYCLE_EVENTS` (render-channel open/close markers) map to
``None``: they carry no content of their own. ``Agent.stream`` skips them by
default and surfaces them as :class:`RawEvent` only when the caller opts in
with ``include_lifecycle=True``. Every other frame maps to a typed event;
frames with no dedicated type (``START`` today, plus any future event) map to
:class:`RawEvent`, so mapping never drops an event.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from novakit.events import AgentEvent, AgentEventFrame
from novakit.tools.approval import ApprovalRequest

if TYPE_CHECKING:
    from novakit.llm.provider import ToolResult

#: Render-channel markers with no content of their own. :func:`map_frame`
#: returns ``None`` for these; ``Agent.stream`` skips them unless the caller
#: passes ``include_lifecycle=True``.
LIFECYCLE_EVENTS: frozenset[AgentEvent] = frozenset(
    {
        AgentEvent.TURN_START,
        AgentEvent.TURN_END,
        AgentEvent.TEXT_START,
        AgentEvent.TEXT_END,
        AgentEvent.REASONING_START,
        AgentEvent.REASONING_END,
    }
)


@dataclass(frozen=True)
class TextDelta:
    """One streamed text chunk (``TEXT_DELTA``)."""

    content: str


@dataclass(frozen=True)
class ReasoningDelta:
    """One streamed reasoning chunk (``REASONING_DELTA``)."""

    content: str


@dataclass(frozen=True)
class ToolCallEvent:
    """A complete tool call announced by the turn (``TOOL_CALL``)."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ToolResultEvent:
    """One executed tool call with the outcome the model saw (``TOOL_RESULT``).

    ``result`` is the original :class:`ToolResult
    <novakit.llm.provider.ToolResult>` object held as-is, not a copy.
    """

    tool_call_id: str
    result: ToolResult


@dataclass(frozen=True)
class ApprovalRequired:
    """A danger-command approval round trip (``APPROVAL_REQUIRED``).

    ``request`` is the typed view when the payload carries a usable id;
    ``payload`` always keeps the original dict the stream carried. When the
    payload id is missing or empty, ``from_dict`` would raise, so ``request``
    is ``None`` instead of dropping the frame.
    """

    request: ApprovalRequest | None
    payload: dict[str, Any]


@dataclass(frozen=True)
class Done:
    """Terminal success frame (``DONE``)."""

    reason: str
    content: str | None


@dataclass(frozen=True)
class Error:
    """Terminal failure frame (``ERROR``).

    Named after the agent event, not ``novakit.llm.provider.Error`` (the
    provider chunk); the two live in different modules.
    """

    reason: str
    message: str


@dataclass(frozen=True)
class SessionStarted:
    """Session announcement at the head of every request (``SESSION``)."""

    session_id: str


@dataclass(frozen=True)
class Retry:
    """A provider transport retry notice (``RETRY``)."""

    attempt: int
    total: int
    wait_seconds: float
    reason: str


@dataclass(frozen=True)
class ToolInputStart:
    """The model started composing one tool call's arguments."""

    id: str
    name: str


@dataclass(frozen=True)
class ToolInputDelta:
    """One chunk of a tool call's raw argument text."""

    id: str
    name: str
    delta: str


@dataclass(frozen=True)
class ToolInputEnd:
    """A tool call's argument text is complete; execution has not started."""

    id: str
    name: str


@dataclass(frozen=True)
class ToolInputError:
    """A tool call's argument text could not be decoded."""

    id: str
    name: str
    raw: str


@dataclass(frozen=True)
class CompactionEvent:
    """Compaction progress frame (``COMPACTION_START``/``DELTA``/``END``).

    ``CONTEXT_UPDATE`` rides the same type: it is the same progress channel
    (usage pill before/after a compaction), so ``event`` names the exact
    frame and ``data`` is the original payload dict held as-is.
    """

    event: AgentEvent
    data: object


@dataclass(frozen=True)
class ApprovalResult:
    """An approval round trip resolved (``APPROVAL_RESULT``)."""

    approved: bool
    request_id: str


@dataclass(frozen=True)
class ApprovalHeartbeat:
    """An approval wait is still pending (``APPROVAL_HEARTBEAT``)."""

    # shortcut: payload is always None; kept as its own type so match arms
    # stay exhaustive, drop when heartbeats start carrying data.


@dataclass(frozen=True)
class RawEvent:
    """Any frame with no dedicated typed mapping, held as-is.

    Covers ``START`` today (plus unknown future events), and the
    :data:`LIFECYCLE_EVENTS` frames when the caller opts into them via
    ``Agent.stream(..., include_lifecycle=True)``.
    """

    event: AgentEvent
    data: object


#: Every typed event :func:`map_frame` can return.
TypedAgentEvent = (
    TextDelta
    | ReasoningDelta
    | ToolCallEvent
    | ToolResultEvent
    | ApprovalRequired
    | Done
    | Error
    | SessionStarted
    | Retry
    | ToolInputStart
    | ToolInputDelta
    | ToolInputEnd
    | ToolInputError
    | CompactionEvent
    | ApprovalResult
    | ApprovalHeartbeat
    | RawEvent
)


def _text_field(data: object, name: str) -> str:
    """Read one string field from a chunk object or a payload dict."""
    value = data.get(name, "") if isinstance(data, dict) else getattr(data, name, "")
    return value if isinstance(value, str) else ""


def _payload_dict(data: object) -> dict[str, Any]:
    """Coerce a frame payload to a dict, tolerating non-dict payloads."""
    return data if isinstance(data, dict) else {}


def map_frame(event: AgentEvent, data: object) -> TypedAgentEvent | None:
    """Map one ``chat_stream`` frame to its typed event.

    Args:
        event: Frame kind from ``chat_stream``.
        data: Frame payload; shape varies per event (string, dict payload,
            or ``llm`` chunk object).

    Returns:
        The typed event, or ``None`` for :data:`LIFECYCLE_EVENTS` frames.
        Unmapped non-lifecycle frames return :class:`RawEvent`, never
        ``None``, so callers lose no events.
    """
    if event in LIFECYCLE_EVENTS:
        return None
    match event:
        case AgentEvent.SESSION:
            return SessionStarted(
                session_id=data if isinstance(data, str) else "",
            )
        case AgentEvent.TEXT_DELTA:
            return TextDelta(content=data if isinstance(data, str) else "")
        case AgentEvent.REASONING_DELTA:
            return ReasoningDelta(content=data if isinstance(data, str) else "")
        case AgentEvent.TOOL_CALL:
            return ToolCallEvent(
                id=_text_field(data, "id"),
                name=_text_field(data, "name"),
                arguments=_text_field(data, "arguments"),
            )
        case AgentEvent.TOOL_RESULT:
            payload = _payload_dict(data)
            return ToolResultEvent(
                tool_call_id=payload.get("tool_call_id", "")
                if isinstance(payload.get("tool_call_id"), str)
                else "",
                result=cast("ToolResult", payload.get("result")),
            )
        case AgentEvent.APPROVAL_REQUIRED:
            payload = _payload_dict(data)
            try:
                request = ApprovalRequest.from_dict(payload)
            except ValueError:
                # shortcut: empty id cannot resolve back; keep the raw
                # payload instead of dropping the frame.
                request = None
            return ApprovalRequired(request=request, payload=payload)
        case AgentEvent.DONE:
            payload = _payload_dict(data)
            reason = payload.get("reason", "")
            content = payload.get("content")
            return Done(
                reason=reason if isinstance(reason, str) else "",
                content=content if isinstance(content, str) else None,
            )
        case AgentEvent.ERROR:
            payload = _payload_dict(data)
            reason = payload.get("reason", "")
            message = payload.get("message", "")
            return Error(
                reason=reason if isinstance(reason, str) else "",
                message=message if isinstance(message, str) else "",
            )
        case AgentEvent.RETRY:
            payload = _payload_dict(data)
            attempt = payload.get("attempt", 0)
            total = payload.get("total", 0)
            wait = payload.get("wait_seconds", 0.0)
            reason = payload.get("reason", "")
            return Retry(
                attempt=attempt if isinstance(attempt, int) else 0,
                total=total if isinstance(total, int) else 0,
                wait_seconds=float(wait) if isinstance(wait, (int, float)) else 0.0,
                reason=reason if isinstance(reason, str) else "",
            )
        case AgentEvent.TOOL_INPUT_START:
            return ToolInputStart(
                id=_text_field(data, "id"), name=_text_field(data, "name")
            )
        case AgentEvent.TOOL_INPUT_DELTA:
            return ToolInputDelta(
                id=_text_field(data, "id"),
                name=_text_field(data, "name"),
                delta=_text_field(data, "delta"),
            )
        case AgentEvent.TOOL_INPUT_END:
            return ToolInputEnd(
                id=_text_field(data, "id"), name=_text_field(data, "name")
            )
        case AgentEvent.TOOL_INPUT_ERROR:
            return ToolInputError(
                id=_text_field(data, "id"),
                name=_text_field(data, "name"),
                raw=_text_field(data, "raw"),
            )
        case (
            AgentEvent.COMPACTION_START
            | AgentEvent.COMPACTION_DELTA
            | AgentEvent.COMPACTION_END
            | AgentEvent.CONTEXT_UPDATE
        ):
            return CompactionEvent(event=event, data=data)
        case AgentEvent.APPROVAL_RESULT:
            payload = _payload_dict(data)
            request_id = payload.get("id", "")
            return ApprovalResult(
                approved=bool(payload.get("approved", False)),
                request_id=request_id if isinstance(request_id, str) else "",
            )
        case AgentEvent.APPROVAL_HEARTBEAT:
            return ApprovalHeartbeat()
        case _:
            return RawEvent(event=event, data=data)


async def typed_stream(
    frames: AsyncGenerator[AgentEventFrame, None],
    *,
    include_lifecycle: bool = False,
) -> AsyncGenerator[TypedAgentEvent, None]:
    """Yield typed events for a raw frame stream.

    Maps every frame with :func:`map_frame`; lifecycle markers (which map to
    ``None``) are dropped unless ``include_lifecycle`` surfaces them as
    :class:`RawEvent`. ``SESSION`` always surfaces as ``SessionStarted``
    because it never maps to ``None``.

    Args:
        frames: Raw ``(AgentEvent, data)`` frames in wire order.
        include_lifecycle: Yield render-channel markers as ``RawEvent``
            instead of skipping them.

    Yields:
        Typed events in wire order; frames with no dedicated type surface
        as ``RawEvent``.
    """
    async for event, data in frames:
        typed = map_frame(event, data)
        if typed is None:
            if include_lifecycle:
                yield RawEvent(event=event, data=data)
            continue
        yield typed


__all__ = [
    "LIFECYCLE_EVENTS",
    "ApprovalHeartbeat",
    "ApprovalRequired",
    "ApprovalResult",
    "CompactionEvent",
    "Done",
    "Error",
    "RawEvent",
    "ReasoningDelta",
    "Retry",
    "SessionStarted",
    "TextDelta",
    "ToolCallEvent",
    "ToolInputDelta",
    "ToolInputEnd",
    "ToolInputError",
    "ToolInputStart",
    "ToolResultEvent",
    "TypedAgentEvent",
    "map_frame",
    "typed_stream",
]

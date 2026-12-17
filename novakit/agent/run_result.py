"""One-shot run results and the thin session-bound Conversation wrapper.

``Agent.run`` collects the frames of one ``chat_stream`` request into a single
:class:`RunResult` instead of asking every caller to reimplement the
accumulation. :class:`Conversation` is the same idea for back-and-forth chats:
it only remembers the session id and delegates every turn to its agent, so it
carries no history, no tools, and no other state.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from novakit.events import AgentEvent, AgentEventFrame
from novakit.pricing import estimate_cost_from_prices

if TYPE_CHECKING:
    from novakit.agent.core import Agent


@dataclass(frozen=True)
class ErrorInfo:
    """Machine-readable failure for one run.

    Carries the terminal ``ERROR`` frame's reason and message unchanged, so a
    ``max_iterations`` overflow stays distinguishable from other failures.
    """

    reason: str
    message: str


@dataclass(frozen=True)
class RunUsage:
    """Per-run token totals summed over every model turn of the request.

    Each field is ``None`` when no provider turn reported that counter --
    ``None`` means unknown (the vendor stayed silent), never zero. A turn
    that reports nothing contributes nothing; a field is non-``None`` as soon
    as at least one turn reports it.
    """

    tokens_input: int | None
    tokens_output: int | None
    cache_read_tokens: int | None


@dataclass(frozen=True)
class ToolCallRecord:
    """One executed tool call paired with the result the model saw."""

    name: str
    arguments: str
    content: str
    success: bool


@dataclass(frozen=True)
class RunResult:
    """Everything one ``Agent.run`` call produced.

    ``text`` passes the terminal ``DONE`` payload's content through unchanged:
    an empty answer stays ``""``, and only a missing or non-string content
    becomes ``None``. ``stop_reason`` is the ``DONE`` reason verbatim
    (``completed``, ``requires_input``, ``stopped``), ``"max_iterations"``
    when the request hit the iteration cap, or ``"error"`` for any other
    failure; ``error`` is ``None`` exactly when the run completed.
    """

    text: str | None
    session_id: str | None
    stop_reason: str
    usage: RunUsage
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    cost: float | None = None
    error: ErrorInfo | None = None


class _RunStats:
    """Per-request token accumulator threaded through the turn loop.

    One instance is created per ``run`` call and handed down through private
    ``stats`` parameters, so sequential runs never share counters. Like
    ``chat_stream`` itself, concurrent requests on one agent remain
    unsupported: the stats object stays per-call, but the session, abort
    signal, and provider stream underneath are still single-flight.
    """

    __slots__ = ("_cache_read_tokens", "_tokens_input", "_tokens_output")

    def __init__(self) -> None:
        """Start every counter unknown until a turn reports it."""
        self._tokens_input: int | None = None
        self._tokens_output: int | None = None
        self._cache_read_tokens: int | None = None

    def add(
        self,
        tokens_input: int | None,
        tokens_output: int | None,
        cache_read_tokens: int | None,
    ) -> None:
        """Add one turn's counters; ``None`` contributes nothing.

        Args:
            tokens_input: Prompt tokens reported by this turn, if any.
            tokens_output: Completion tokens reported by this turn, if any.
            cache_read_tokens: Cache-served tokens reported by this turn.
        """
        if tokens_input is not None:
            self._tokens_input = (self._tokens_input or 0) + tokens_input
        if tokens_output is not None:
            self._tokens_output = (self._tokens_output or 0) + tokens_output
        if cache_read_tokens is not None:
            self._cache_read_tokens = (self._cache_read_tokens or 0) + cache_read_tokens

    def build(self) -> RunUsage:
        """Freeze the accumulated counters into a ``RunUsage``.

        Returns:
            Usage with per-field ``None`` preserved for unreported counters.
        """
        return RunUsage(
            tokens_input=self._tokens_input,
            tokens_output=self._tokens_output,
            cache_read_tokens=self._cache_read_tokens,
        )


class _ToolCallTracker:
    """Pair ``TOOL_CALL`` frames with their ``TOOL_RESULT`` frames by call id.

    A result whose id was never announced -- for example a cancellation
    persisted for a call the stream aborted before announcing -- carries no
    name or arguments to record, so it is ignored rather than kept as a
    nameless entry.
    """

    def __init__(self) -> None:
        """Start with no pending calls and no records."""
        self._pending: dict[str, tuple[str, str]] = {}
        self._records: list[ToolCallRecord] = []

    def add_call(self, call_id: str, name: str, arguments: str) -> None:
        """Remember one announced call until its result arrives.

        Args:
            call_id: Stream pairing key from the call frame.
            name: Tool name requested by the model.
            arguments: Raw JSON argument text from the call frame.
        """
        self._pending[call_id] = (name, arguments)

    def add_result(self, tool_call_id: str, content: str, success: bool) -> None:
        """Append the record for a result whose call was announced.

        Args:
            tool_call_id: Pairing key from the result frame.
            content: Result content the model saw.
            success: Whether the tool reported success.
        """
        # shortcut: an unpaired result has no name/arguments worth keeping.
        call = self._pending.pop(tool_call_id, None)
        if call is None:
            return
        name, arguments = call
        self._records.append(
            ToolCallRecord(
                name=name, arguments=arguments, content=content, success=success
            )
        )

    @property
    def records(self) -> list[ToolCallRecord]:
        """Return paired records in stream order.

        Returns:
            A copy of the records paired so far.
        """
        return list(self._records)


class RunCollector:
    """Fold one request's frames into a ``RunResult`` (used by ``Agent.run``).

    Holds a per-request :class:`_RunStats` (exposed as :attr:`stats` so the
    turn loop can accumulate token counters through it) and a
    :class:`_ToolCallTracker` pairing ``TOOL_CALL`` frames with their
    ``TOOL_RESULT`` frames. Feed every frame of one ``_stream_request`` call
    to :meth:`observe`, then call :meth:`finish` once for the result.
    """

    def __init__(self) -> None:
        """Start with unknown text/session, an empty reason, and no error."""
        self._stats = _RunStats()
        self._tracker = _ToolCallTracker()
        self._session_id: str | None = None
        self._text: str | None = None
        self._stop_reason = ""
        self._error: ErrorInfo | None = None

    @property
    def stats(self) -> _RunStats:
        """Per-request token accumulator threaded through the turn loop.

        Returns:
            The collector's stats object, shared with the running request.
        """
        return self._stats

    def observe(self, event: AgentEvent, data: object) -> None:
        """Fold one frame into the pending result.

        Args:
            event: Frame kind from ``chat_stream``.
            data: Frame payload; shape varies per event.
        """
        if event is AgentEvent.SESSION:
            if isinstance(data, str):
                self._session_id = data
        elif event is AgentEvent.TOOL_CALL:
            call = cast(Any, data)
            self._tracker.add_call(call.id, call.name, call.arguments)
        elif event is AgentEvent.TOOL_RESULT:
            payload = data if isinstance(data, dict) else {}
            result = payload.get("result")
            self._tracker.add_result(
                str(payload.get("tool_call_id") or ""),
                getattr(result, "content", ""),
                bool(getattr(result, "success", False)),
            )
        elif event is AgentEvent.DONE:
            payload = data if isinstance(data, dict) else {}
            reason = payload.get("reason", "")
            self._stop_reason = reason if isinstance(reason, str) else ""
            content = payload.get("content")
            self._text = content if isinstance(content, str) else None
        elif event is AgentEvent.ERROR:
            payload = data if isinstance(data, dict) else {}
            reason = payload.get("reason", "error")
            reason = reason if isinstance(reason, str) else "error"
            message = payload.get("message", "")
            message = message if isinstance(message, str) else ""
            self._stop_reason = (
                "max_iterations" if reason == "max_iterations" else "error"
            )
            self._error = ErrorInfo(reason=reason, message=message)

    def finish(
        self,
        *,
        price_lookup: Callable[[str], Mapping[str, float] | None] | None,
        model: str,
    ) -> RunResult:
        """Build the result from the observed frames.

        Args:
            price_lookup: Optional model-to-price mapping (keys ``input``,
                ``output``, ``cache_read`` from ``novakit.pricing``) used to
                estimate ``cost`` for ``model``. When omitted, or when the
                lookup returns ``None``, ``cost`` is ``None``.
            model: Model id passed to ``price_lookup``.

        Returns:
            The request's text, session id, stop reason, usage, paired tool
            calls, optional cost, and optional error.
        """
        usage = self._stats.build()
        cost: float | None = None
        if price_lookup is not None:
            cost = estimate_cost_from_prices(
                price_lookup(model),
                usage.tokens_input,
                usage.tokens_output,
                usage.cache_read_tokens,
            )
        return RunResult(
            text=self._text,
            session_id=self._session_id,
            stop_reason=self._stop_reason,
            usage=usage,
            tool_calls=self._tracker.records,
            cost=cost,
            error=self._error,
        )


@dataclass
class Conversation:
    """Thin session-bound wrapper over one agent.

    Only the session id is stored (initially ``None`` for a new chat); there
    is no message history and no other state. :meth:`run` delegates to
    ``Agent.run`` and adopts the result's session id, :meth:`stream`
    re-yields ``chat_stream`` frames untouched while adopting each
    ``SESSION`` frame's id.
    """

    agent: Agent
    session_id: str | None = None

    async def run(
        self,
        text: str,
        price_lookup: Callable[[str], Mapping[str, float] | None] | None = None,
    ) -> RunResult:
        """Run one turn on the stored session and remember it.

        Args:
            text: User message for this turn.
            price_lookup: Optional model-to-price mapping for ``cost``.

        Returns:
            The turn's result; ``session_id`` is stored for the next turn.
        """
        result = await self.agent.run(
            text, session_id=self.session_id, price_lookup=price_lookup
        )
        self.session_id = result.session_id
        return result

    async def stream(self, text: str) -> AsyncGenerator[AgentEventFrame, None]:
        """Yield ``chat_stream`` frames while tracking the session id.

        Args:
            text: User message for this turn.

        Yields:
            Agent event frames in wire order, unmodified.
        """
        async for event, data in self.agent.chat_stream(
            text, session_id=self.session_id
        ):
            if event is AgentEvent.SESSION and isinstance(data, str):
                self.session_id = data
            yield event, data


__all__ = [
    "Conversation",
    "ErrorInfo",
    "RunCollector",
    "RunResult",
    "RunUsage",
    "ToolCallRecord",
]

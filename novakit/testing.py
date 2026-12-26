"""Deterministic scripted LLM provider for offline tests.

``ScriptedProvider`` replays a fixed list of :class:`Turn` objects -- one per
model call -- so tests control exactly what the model "says" without network
access or prompt-dependent output. Each recorded request is kept on
:attr:`ScriptedProvider.requests` for assertions.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Any

from novakit.llm.provider import (
    ChatStreamEvent,
    Done,
    Error,
    LLMProvider,
    ReasoningDelta,
    TextDelta,
    ToolCall,
)
from novakit.llm.tokenizer import estimate_tokens_by_type

#: Kind tag for a plain text reply turn.
TEXT = "text"
#: Kind tag for a tool-call turn.
TOOL = "tool"
#: Kind tag for a simulated provider failure.
ERROR = "error"
#: Kind tag for a reasoning-then-text turn.
REASONING = "reasoning"


@dataclass(frozen=True)
class Turn:
    """One scripted model reply.

    Build instances with the factory methods, not the raw constructor: each
    factory documents the exact events the turn emits. A turn with several
    tool calls emits one :class:`ToolCall` per call, then a single ``Done``;
    use :meth:`tool_calls` for that (passing several ``(name, arguments)``
    pairs), :meth:`tool_call` for the single-call case.
    """

    kind: str
    content: str = ""
    reasoning: str = ""
    message: str = ""
    calls: tuple[tuple[str, dict[str, Any]], ...] = ()

    @classmethod
    def text(cls, content: str) -> Turn:
        """Reply with plain text (emits ``TextDelta`` then ``Done``).

        Args:
            content: The full reply text, also carried on ``Done.content``.

        Returns:
            A text turn.
        """
        return cls(kind=TEXT, content=content)

    @classmethod
    def tool_call(cls, name: str, arguments: dict[str, Any] | None = None) -> Turn:
        """Request one tool call (emits ``ToolCall`` then ``Done``).

        Args:
            name: Tool name the model requests.
            arguments: JSON-serializable arguments; defaults to ``{}``.

        Returns:
            A single-call tool turn.
        """
        return cls(kind=TOOL, calls=((name, dict(arguments or {})),))

    @classmethod
    def tool_calls(cls, *calls: tuple[str, dict[str, Any] | None]) -> Turn:
        """Request several tool calls in one turn.

        Args:
            calls: ``(name, arguments)`` pairs emitted in order; an
                arguments entry of ``None`` means ``{}``.

        Returns:
            A multi-call tool turn ending with one ``Done`` whose
            ``tool_calls`` holds every call.

        Raises:
            ValueError: When no calls are given.
        """
        if not calls:
            raise ValueError("Turn.tool_calls requires at least one call")
        return cls(
            kind=TOOL,
            calls=tuple((name, dict(args or {})) for name, args in calls),
        )

    @classmethod
    def error(cls, message: str) -> Turn:
        """Fail the turn (emits a single ``Error``).

        Args:
            message: The failure detail carried on ``Error.message``.

        Returns:
            An error turn.
        """
        return cls(kind=ERROR, message=message)

    @classmethod
    def reasoning_then_text(cls, reasoning: str, text: str) -> Turn:
        """Think first, then answer.

        Args:
            reasoning: Content of the ``ReasoningDelta`` chunk.
            text: Final answer, emitted as ``TextDelta`` and ``Done.content``.

        Returns:
            A reasoning turn.
        """
        return cls(kind=REASONING, reasoning=reasoning, content=text)


@dataclass
class ScriptedRequest:
    """One model call as seen by the provider, kept for test assertions."""

    messages: list
    tools: list[dict] | None
    model: str
    temperature: float | None = None


class ScriptedProvider(LLMProvider):
    """Replay scripted turns, one per model call.

    Unlike :class:`FakerLLMProvider` -- which derives deterministic replies
    from the request content -- this provider ignores the request and replays
    the script verbatim, so each test pins the exact event sequence.
    """

    def __init__(self, turns: list[Turn] | tuple[Turn, ...]) -> None:
        """Store the script; every model call consumes the next turn.

        Args:
            turns: Scripted replies in call order.
        """
        self._turns = list(turns)
        self._next = 0
        self._call_seq = 0
        self.requests: list[ScriptedRequest] = []

    def _take_turn(self) -> Turn:
        if self._next >= len(self._turns):
            raise RuntimeError(
                "ScriptedProvider script exhausted: model call "
                f"#{self._next + 1} but the script holds only "
                f"{len(self._turns)} turn(s)."
            )
        turn = self._turns[self._next]
        self._next += 1
        return turn

    def _next_call_id(self) -> str:
        self._call_seq += 1
        return f"call_scripted_{self._call_seq:04d}"

    async def chat_stream(
        self,
        messages: list,
        model: str = "gpt-4o",
        tools: list[dict] | None = None,
        abort_event: asyncio.Event | None = None,
        total_timeout_seconds: int | None = None,
        session_id: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        **kwargs: object,
    ) -> AsyncGenerator[ChatStreamEvent, None]:
        """Replay the next scripted turn as stream events.

        Args:
            messages: Conversation history; recorded, not interpreted.
            model: Model id; recorded on the request.
            tools: Tool schemas; recorded on the request.
            abort_event: When already set, yields ``Done(aborted=True)``
                without consuming a script turn.
            total_timeout_seconds: Accepted for interface compatibility, unused.
            session_id: Accepted for interface compatibility, unused.
            reasoning_effort: Accepted for interface compatibility, unused.

        Yields:
            The scripted turn's events, always ending with ``Done``/``Error``.

        Raises:
            RuntimeError: When the script has no turns left.
        """
        if abort_event is not None and abort_event.is_set():
            yield Done(content="", aborted=True)
            return
        turn = self._take_turn()
        self.requests.append(
            ScriptedRequest(
                messages=list(messages),
                tools=tools,
                model=model,
                temperature=temperature,
            )
        )
        if turn.kind == TEXT:
            yield TextDelta(content=turn.content)
            yield Done(content=turn.content)
        elif turn.kind == TOOL:
            calls = [
                ToolCall(
                    id=self._next_call_id(),
                    name=name,
                    arguments=json.dumps(args, ensure_ascii=False),
                )
                for name, args in turn.calls
            ]
            for call in calls:
                yield call
            yield Done(content="", tool_calls=calls)
        elif turn.kind == REASONING:
            yield ReasoningDelta(content=turn.reasoning)
            yield TextDelta(content=turn.content)
            yield Done(content=turn.content)
        else:
            yield Error(message=turn.message)

    async def chat(
        self,
        messages: list,
        model: str = "gpt-4o",
        stream: bool = False,
        tools: list[dict] | None = None,
        *,
        abort_event: asyncio.Event | None = None,
        session_id: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
        **kwargs: object,
    ) -> Done | Error:
        """Replay the next scripted turn without streaming.

        Args:
            messages: Conversation history; recorded, not interpreted.
            model: Model id; recorded on the request.
            stream: Accepted for interface compatibility, unused.
            tools: Tool schemas; recorded on the request.
            abort_event: Passed through to :meth:`chat_stream`.
            session_id: Accepted for interface compatibility, unused.
            reasoning_effort: Accepted for interface compatibility, unused.

        Returns:
            The turn's terminal ``Done`` (or ``Error``), collected from the
            provider's own :meth:`chat_stream` so both paths share one
            event-building implementation.
        """
        result: Done | Error = Done(content="")
        passthrough: dict[str, Any] = dict(kwargs)
        async for event in self.chat_stream(
            messages,
            model=model,
            tools=tools,
            abort_event=abort_event,
            session_id=session_id,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            **passthrough,
        ):
            if isinstance(event, (Done, Error)):
                result = event
        return result

    async def count_tokens(self, text: str, model: str | None = None) -> int:
        """Estimate tokens with the shared character-based heuristic.

        Args:
            text: Text to estimate.
            model: Accepted for interface compatibility, unused.

        Returns:
            Offline estimate from ``estimate_tokens_by_type``; no network.
        """
        return estimate_tokens_by_type(text)

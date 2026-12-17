"""OpenAI Chat Completions SSE stream translation."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable

from novakit.llm.accumulator import StreamAccumulator
from novakit.llm.provider import (
    ChatStreamEvent,
    Done,
    Error,
    ReasoningDelta,
    TextDelta,
    ToolCall,
    ToolInputDelta,
    ToolInputEnd,
    ToolInputError,
    ToolInputStart,
)
from novakit.llm.stream_driver import StreamParser, output_limit_error

log = logging.getLogger("novakit.llm.providers.openai_chat")

_MAX_TOOL_CALLS = 64


def _cached_tokens_from_usage(usage: object) -> int | None:
    """Extract prompt-cache hits from a Chat Completions usage payload.

    Official API reports them as ``usage.prompt_tokens_details.cached_tokens``;
    gateways that stay silent yield None (unknown, not zero).
    """
    if not isinstance(usage, dict):
        return None
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, dict):
        return None
    cached = details.get("cached_tokens")
    return int(cached) if cached is not None else None


class _OpenAIChatStreamParser(StreamParser):
    """Translate OpenAI Chat Completions SSE deltas into provider stream events.

    Owns the per-turn tool-call assembly; text and token totals live on the
    shared accumulator. The stream ends early only on ``finish_reason ==
    "tool_calls"``; ``"stop"`` reads on to ``[DONE]``/EOF, matching the current
    behaviour.
    """

    def __init__(self, reasoning_field: str) -> None:
        super().__init__()
        self._reasoning_field = reasoning_field
        self._tool_calls: dict[int, dict[str, object]] = {}
        self._finish_reason: str | None = None

    def feed(self, event: dict, acc: StreamAccumulator) -> Iterable[ChatStreamEvent]:
        usage = event.get("usage")
        if isinstance(usage, dict):
            # Providers report usage in a trailing chunk that carries no
            # choices; it is the only exact token count available.
            if usage.get("prompt_tokens") is not None:
                acc.tokens_input = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                acc.tokens_output = int(usage["completion_tokens"])
            cached = _cached_tokens_from_usage(usage)
            if cached is not None:
                acc.cache_read_tokens = cached

        choices = event.get("choices")
        if not isinstance(choices, list) or not choices:
            return
        choice = choices[0]
        delta = choice.get("delta", {})

        reasoning = delta.get(self._reasoning_field, "")
        if reasoning:
            yield ReasoningDelta(content=reasoning)

        if isinstance(delta.get("tool_calls"), list):
            for tc in delta["tool_calls"]:
                index = tc.get("index", 0)
                if index not in self._tool_calls:
                    if len(self._tool_calls) >= _MAX_TOOL_CALLS:
                        continue
                    self._tool_calls[index] = {
                        "id": tc.get("id", f"call_{index}"),
                        "name": "",
                        "arguments": "",
                        "started": False,
                        "got_id": bool(tc.get("id")),
                        "ended": False,
                        "invalid": False,
                        "yielded": False,
                    }

                if tc.get("id"):
                    self._tool_calls[index]["id"] = tc["id"]
                    self._tool_calls[index]["got_id"] = True

                func = tc.get("function", {})
                if func.get("name"):
                    self._tool_calls[index]["name"] = func["name"]
                if (
                    not self._tool_calls[index]["started"]
                    and self._tool_calls[index]["got_id"]
                    and self._tool_calls[index]["name"]
                ):
                    self._tool_calls[index]["started"] = True
                    yield ToolInputStart(
                        id=str(self._tool_calls[index]["id"]),
                        name=str(self._tool_calls[index]["name"]),
                    )
                if func.get("arguments"):
                    argument_delta = str(func["arguments"])
                    current = str(self._tool_calls[index]["arguments"] or "")
                    self._tool_calls[index]["arguments"] = current + argument_delta
                    acc.guard_tool_args(len(current + argument_delta))
                    if self._tool_calls[index]["started"]:
                        yield ToolInputDelta(
                            id=str(self._tool_calls[index]["id"]),
                            name=str(self._tool_calls[index]["name"]),
                            delta=argument_delta,
                        )

                arguments = str(self._tool_calls[index]["arguments"] or "")
                if (
                    self._tool_calls[index]["name"]
                    and arguments
                    and not self._tool_calls[index]["yielded"]
                ):
                    try:
                        json.loads(arguments)
                    except json.JSONDecodeError:
                        pass
                    else:
                        if not self._tool_calls[index]["ended"]:
                            self._tool_calls[index]["ended"] = True
                            yield ToolInputEnd(
                                id=str(self._tool_calls[index]["id"]),
                                name=str(self._tool_calls[index]["name"]),
                            )
                        self._tool_calls[index]["yielded"] = True
                        yield ToolCall(
                            id=str(self._tool_calls[index]["id"]),
                            name=str(self._tool_calls[index]["name"]),
                            arguments=arguments,
                        )

        content = delta.get("content", "")
        if content:
            acc.add_text(content)
            yield TextDelta(content=content)

        finish_reason = choice.get("finish_reason")
        if finish_reason:
            self._finish_reason = finish_reason
        if finish_reason == "tool_calls":
            self.finished = True
            for state in self._tool_calls.values():
                if not state["started"] or state["yielded"]:
                    continue
                state["invalid"] = True
                if not state["ended"]:
                    state["ended"] = True
                    yield ToolInputEnd(
                        id=str(state["id"]),
                        name=str(state["name"]),
                    )
                yield ToolInputError(
                    id=str(state["id"]),
                    name=str(state["name"]),
                    raw=str(state["arguments"] or ""),
                )

    def build_done(self, acc: StreamAccumulator) -> Done | Error:
        tool_calls = [
            ToolCall(
                id=str(tool_state["id"]),
                name=str(tool_state["name"]),
                arguments=str(tool_state["arguments"] or "{}"),
            )
            for _, tool_state in sorted(self._tool_calls.items())
            if tool_state["name"] and not tool_state.get("invalid")
        ]
        # A turn that hit the output-token limit without producing any answer
        # (all budget spent on reasoning) is a failure, not an empty answer.
        if not acc.content and not tool_calls and self._finish_reason == "length":
            return output_limit_error("finish_reason=length")
        return Done(
            content=acc.content,
            tool_calls=tool_calls,
            tokens_input=acc.tokens_input,
            tokens_output=acc.tokens_output,
            cache_read_tokens=acc.cache_read_tokens,
        )

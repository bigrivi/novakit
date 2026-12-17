"""OpenAI Responses SSE stream translation and stream-failure reporting."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from typing import TYPE_CHECKING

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
from novakit.llm.stream_driver import StreamParser

if TYPE_CHECKING:
    from novakit.llm.providers.openai_responses import OpenAIResponsesProvider

log = logging.getLogger("novakit.llm.providers.openai_responses")


def _collect_tool_calls(tool_calls_by_index: dict[int, dict]) -> list[ToolCall]:
    """Tool calls assembled from the stream, in output order.

    Prefers the ones already emitted to the caller, since those are the calls
    the turn actually acted on; falls back to anything with a name for
    gateways that deliver a tool call whole instead of in deltas.
    """
    emitted = [
        ToolCall(
            id=str(v["id"]),
            name=str(v["name"]),
            arguments=str(v.get("arguments") or "{}"),
        )
        for _, v in sorted(tool_calls_by_index.items())
        if v.get("name") and v.get("emitted") and not v.get("invalid")
    ]
    if emitted:
        return emitted
    return [
        ToolCall(
            id=str(v["id"]),
            name=str(v["name"]),
            arguments=str(v.get("arguments") or "{}"),
        )
        for _, v in sorted(tool_calls_by_index.items())
        if v.get("name") and not v.get("invalid")
    ]


class _ResponsesStreamParser(StreamParser):
    """Translate OpenAI Responses SSE events into provider stream events.

    ``response.completed`` is the terminal event; reaching EOF without it is a
    truncated response, reported through :meth:`on_eof`. A failure the server
    reports inside the stream, or an exception while reading, is turned into a
    partial ``Error`` that carries whatever text had already arrived.
    """

    def __init__(self, provider: OpenAIResponsesProvider) -> None:
        super().__init__()
        self._provider = provider
        self._tool_calls: dict[int, dict] = {}
        self._saw_completed = False

    def feed(self, event: dict, acc: StreamAccumulator) -> Iterable[ChatStreamEvent]:
        event_type = event.get("type", "")

        # response.completed is the end of the stream. Carrying on would mean
        # waiting for the peer to close a connection it may hold open forever.
        if event_type == "response.completed":
            response_obj = event.get("response", {})
            response_obj = response_obj if isinstance(response_obj, dict) else {}
            usage = response_obj.get("usage", {})
            if isinstance(usage, dict):
                acc.tokens_input = usage.get("input_tokens")
                acc.tokens_output = usage.get("output_tokens")
                input_details = usage.get("input_tokens_details", {})
                cached = (
                    input_details.get("cached_tokens")
                    if isinstance(input_details, dict)
                    else None
                )
                if cached is not None:
                    acc.cache_read_tokens = int(cached)
            self._saw_completed = True
            self.finished = True
            return

        # A failure the server reports inside the stream.
        if event_type in ("response.failed", "response.incomplete", "error"):
            self.stopped = True
            yield self._provider._partial_error(
                self._provider._server_failure(event_type, event),
                acc.content,
                self._tool_calls,
            )
            return

        if event_type == "response.output_text.delta":
            delta = event.get("delta", "")
            if delta:
                acc.add_text(delta)
                yield TextDelta(content=delta)
            return
        if event_type == "response.reasoning_text.delta":
            delta = event.get("delta", "")
            if delta:
                yield ReasoningDelta(content=delta)
            return
        # Response-level reasoning summary delta (some gateways)
        if event_type == "response.reasoning_summary_text.delta":
            delta = event.get("delta", "")
            if delta:
                yield ReasoningDelta(content=delta)
            return

        if event_type == "response.function_call_arguments.delta":
            output_index = event.get("output_index", 0)
            if output_index not in self._tool_calls:
                self._tool_calls[output_index] = {
                    "id": event.get("item_id", f"call_{output_index}"),
                    "name": "",
                    "arguments": "",
                    "ended": False,
                    "invalid": False,
                    "emitted": False,
                }
            if event.get("delta"):
                self._tool_calls[output_index]["arguments"] = (
                    self._tool_calls[output_index].get("arguments", "") + event["delta"]
                )
                acc.guard_tool_args(
                    len(str(self._tool_calls[output_index].get("arguments", "")))
                )
                state = self._tool_calls[output_index]
                if state.get("name"):
                    yield ToolInputDelta(
                        id=str(state["id"]),
                        name=str(state["name"]),
                        delta=str(event["delta"]),
                    )
            return
        if event_type == "response.output_item.added":
            item = event.get("item", {})
            if item.get("type") == "function_call":
                output_index = event.get("output_index", 0)
                arguments = item.get("arguments", "")
                acc.guard_tool_args(len(str(arguments)))
                self._tool_calls[output_index] = {
                    "id": item.get("call_id", item.get("id", f"call_{output_index}")),
                    "name": item.get("name", ""),
                    "arguments": arguments,
                    "ended": False,
                    "invalid": False,
                    "emitted": False,
                }
                if item.get("name"):
                    yield ToolInputStart(
                        id=str(self._tool_calls[output_index]["id"]),
                        name=str(item["name"]),
                    )
            return
        if event_type == "response.output_item.done":
            item = event.get("item", {})
            if item.get("type") == "function_call":
                output_index = event.get("output_index", 0)
                call_state = self._tool_calls.get(output_index)
                if call_state is None:
                    call_state = {
                        "id": item.get(
                            "call_id", item.get("id", f"call_{output_index}")
                        ),
                        "name": "",
                        "arguments": "",
                        "ended": False,
                        "invalid": False,
                        "emitted": False,
                    }
                    self._tool_calls[output_index] = call_state
                if item.get("arguments"):
                    acc.guard_tool_args(len(str(item["arguments"])))
                    call_state["arguments"] = item["arguments"]
                if item.get("name"):
                    call_state["name"] = item["name"]
                if call_state.get("name") and not call_state.get("emitted"):
                    call_state["emitted"] = True
                    yield from self._finish_tool_input(call_state)
            return
        if event_type == "response.function_call_arguments.done":
            output_index = event.get("output_index", 0)
            pending = self._tool_calls.get(output_index)
            if pending and pending.get("name") and not pending.get("emitted"):
                pending["emitted"] = True
                yield from self._finish_tool_input(pending)
            return

        # unknown -> ignore
        return

    def _finish_tool_input(self, state: dict) -> list[ChatStreamEvent]:
        events: list[ChatStreamEvent] = []
        if not state.get("ended"):
            state["ended"] = True
            events.append(
                ToolInputEnd(
                    id=str(state["id"]),
                    name=str(state["name"]),
                )
            )
        arguments = str(state.get("arguments") or "{}")
        try:
            json.loads(arguments)
        except json.JSONDecodeError:
            state["invalid"] = True
            events.append(
                ToolInputError(
                    id=str(state["id"]),
                    name=str(state["name"]),
                    raw=arguments,
                )
            )
        else:
            events.append(
                ToolCall(
                    id=str(state["id"]),
                    name=str(state["name"]),
                    arguments=arguments,
                )
            )
        return events

    def build_done(self, acc: StreamAccumulator) -> Done:
        return Done(
            content=acc.content,
            tool_calls=_collect_tool_calls(self._tool_calls),
            tokens_input=acc.tokens_input,
            tokens_output=acc.tokens_output,
            cache_read_tokens=acc.cache_read_tokens,
        )

    def on_eof(self, acc: StreamAccumulator) -> Iterable[ChatStreamEvent]:
        # The protocol's terminal event is response.completed, so reaching the
        # end of the transport without it means the response was cut short.
        if not self._saw_completed:
            yield self._provider._partial_error(
                "stream ended before response.completed",
                acc.content,
                self._tool_calls,
            )
            return
        yield self.build_done(acc)

    def on_exception(self, exc: BaseException, acc: StreamAccumulator) -> Error:
        return self._provider._partial_error(exc, acc.content, self._tool_calls)


def build_partial_error(
    reason: object,
    content: str,
    tool_calls_by_index: dict[int, dict],
) -> Error:
    """Build an Error carrying what the turn had already produced.

    Args:
        reason: The exception or message describing the failure.
        content: Text streamed before the failure.
        tool_calls_by_index: Tool calls seen so far, keyed by output index.

    Returns:
        An Error whose message names the reason and the recovered size, and
        whose fields expose the recovered text and tool calls.
    """
    message = str(reason) or type(reason).__name__
    if content:
        # Report the size, do not claim it survived: the text travels on
        # this event, but whether anything keeps it is up to the consumer.
        message = f"{message}; {len(content)} characters had already arrived"
    return Error(
        message=message,
        content=content,
        tool_calls=_collect_tool_calls(tool_calls_by_index),
    )


def describe_server_failure(event_type: str, event: dict) -> str:
    """Describe a failure the server reported inside the stream.

    Args:
        event_type: The event's ``type`` value.
        event: The decoded event.

    Returns:
        A message naming the event, the server's code if it gave one, and
        its detail, so the reason is not lost behind the event name alone.
    """
    response_obj = event.get("response")
    response_obj = response_obj if isinstance(response_obj, dict) else {}
    error_obj = response_obj.get("error") or event.get("error")
    error_obj = error_obj if isinstance(error_obj, dict) else {}
    code = error_obj.get("code") or error_obj.get("type") or event.get("code") or ""
    detail = error_obj.get("message") or event.get("message") or ""
    if not detail:
        incomplete = response_obj.get("incomplete_details")
        if isinstance(incomplete, dict) and incomplete.get("reason"):
            detail = f"incomplete: {incomplete['reason']}"
    parts = [event_type]
    if code:
        parts.append(f"[{code}]")
    if detail:
        parts.append(str(detail))
    return (
        " ".join(parts) if len(parts) > 1 else f"{event_type} (no detail from server)"
    )

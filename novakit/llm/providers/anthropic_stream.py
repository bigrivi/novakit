"""Anthropic Messages SSE stream translation."""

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
from novakit.llm.stream_driver import (
    StreamParser,
    no_answer_error,
    output_limit_error,
)

log = logging.getLogger("novakit.llm.providers.anthropic")

_MAX_TOOL_CALLS = 64


def _tool_call_parts(tool_call: object) -> tuple[str, str, str] | None:
    """Return (id, name, arguments) for either the OpenAI-nested or host-flat tool call shape."""
    if not isinstance(tool_call, dict):
        # ToolCall.model_dump() is what the agent persists into message history.
        model_dump = getattr(tool_call, "model_dump", None)
        if not callable(model_dump):
            return None
        try:
            tool_call = model_dump()
        except Exception:
            log.debug("Tool call model_dump() failed", exc_info=True)
            return None
        if not isinstance(tool_call, dict):
            return None

    function_payload = tool_call.get("function")
    if isinstance(function_payload, dict):
        tool_name = function_payload.get("name", "")
        arguments = function_payload.get("arguments", "")
    else:
        tool_name = tool_call.get("name", "")
        arguments = tool_call.get("arguments", "")

    tool_call_id = str(tool_call.get("id", "") or "")
    tool_name = str(tool_name or "")
    if not tool_call_id and not tool_name:
        return None
    # Hosts may persist arguments as a JSON string, but Ollama-shaped history keeps a dict.
    if isinstance(arguments, dict):
        arguments = json.dumps(arguments, ensure_ascii=False)
    return tool_call_id, tool_name, str(arguments or "")


def _content_block_index(event: dict) -> int:
    try:
        return int(event.get("index", 0))
    except Exception:
        return 0


def _state_to_tool_call(state: dict) -> ToolCall:
    arguments = state.get("arguments") or state.get("initial_input") or "{}"
    return ToolCall(
        id=str(state.get("id", "")),
        name=str(state.get("name", "")),
        arguments=str(arguments),
    )


def _thinking_provider_meta(thinking_blocks: list[dict]) -> dict | None:
    """Reduce a turn's thinking blocks to the state that cannot be reconstructed later.

    The thinking text is already persisted as the message's reasoning_content, so
    only the signature (which is a signature over that text) and the encrypted
    payload of redacted blocks need carrying. Returns None when there is nothing
    to persist, because the message store keeps NULL rather than an empty object.
    """
    signature: str | None = None
    redacted_entries: list[str] = []
    for block in thinking_blocks:
        block_type = block.get("type")
        if block_type == "thinking":
            block_signature = block.get("signature")
            if (
                signature is None
                and isinstance(block_signature, str)
                and block_signature
            ):
                signature = block_signature
        elif block_type == "redacted_thinking" and block.get("data"):
            redacted_entries.append(str(block["data"]))

    if not signature and not redacted_entries:
        return None
    provider_meta: dict = {}
    if signature:
        provider_meta["thinking_signature"] = signature
    if redacted_entries:
        provider_meta["redacted_thinking"] = redacted_entries
    return provider_meta


class _AnthropicStreamParser(StreamParser):
    """Translate Anthropic Messages SSE events into provider stream events.

    Owns the per-turn tool-call assembly and thinking-block state; text and
    token totals live on the shared accumulator.
    """

    def __init__(self) -> None:
        super().__init__()
        self._tool_calls: dict[int, dict] = {}
        self._thinking_state: dict[int, dict] = {}
        self._final_thinking_blocks: list[dict] = []
        self._stop_reason: str | None = None
        # A malformed tool call is terminal for that call, not a failed turn.
        self._input_error = False

    def feed(self, event: dict, acc: StreamAccumulator) -> Iterable[ChatStreamEvent]:
        event_type = event.get("type", "")

        if event_type == "message_start":
            start_message = event.get("message", {})
            usage = (
                start_message.get("usage", {})
                if isinstance(start_message, dict)
                else {}
            )
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("input_tokens", 0) or 0)
                raw_cache_read = usage.get("cache_read_input_tokens")
                acc.cache_read_tokens = (
                    int(raw_cache_read) if raw_cache_read is not None else None
                )
                cache_creation_tokens = int(
                    usage.get("cache_creation_input_tokens", 0) or 0
                )
                acc.tokens_input = (
                    prompt_tokens + (acc.cache_read_tokens or 0) + cache_creation_tokens
                )
                if usage.get("output_tokens") is not None:
                    try:
                        acc.tokens_output = int(usage["output_tokens"])
                    except Exception:
                        log.debug(
                            "ignoring an unparsable output token count", exc_info=True
                        )
            return

        if event_type == "content_block_start":
            block_index = _content_block_index(event)
            content_block = event.get("content_block", {})
            if not isinstance(content_block, dict):
                return
            content_block_type = content_block.get("type")
            if content_block_type == "text":
                text = content_block.get("text", "")
                if text:
                    acc.add_text(text)
                    yield TextDelta(content=text)
            elif content_block_type == "thinking":
                self._thinking_state[block_index] = {
                    "thinking": content_block.get("thinking", "") or "",
                    "signature": content_block.get("signature", "") or "",
                    "type": "thinking",
                }
            elif content_block_type == "redacted_thinking":
                self._thinking_state[block_index] = {
                    "type": "redacted_thinking",
                    "data": content_block.get("data", "") or "",
                }
            elif content_block_type == "tool_use":
                if (
                    len(self._tool_calls) >= _MAX_TOOL_CALLS
                    and block_index not in self._tool_calls
                ):
                    return
                self._tool_calls[block_index] = {
                    "id": content_block.get("id", f"call_{block_index}"),
                    "name": content_block.get("name", ""),
                    "arguments": "",
                    "yielded": False,
                }
                if self._tool_calls[block_index]["name"]:
                    yield ToolInputStart(
                        id=str(self._tool_calls[block_index]["id"]),
                        name=str(self._tool_calls[block_index]["name"]),
                    )
                initial_tool_input = content_block.get("input")
                if isinstance(initial_tool_input, dict) and initial_tool_input:
                    try:
                        initial_input_json = json.dumps(
                            initial_tool_input, ensure_ascii=False
                        )
                        if initial_input_json != "{}":
                            self._tool_calls[block_index]["initial_input"] = (
                                initial_input_json
                            )
                    except Exception:
                        log.debug("ignoring an unparsable tool input", exc_info=True)
            return

        if event_type == "content_block_delta":
            block_index = _content_block_index(event)
            delta = event.get("delta", {})
            if not isinstance(delta, dict):
                return
            delta_type = delta.get("type")
            if delta_type == "text_delta":
                text = delta.get("text", "")
                if text:
                    acc.add_text(text)
                    yield TextDelta(content=text)
            elif delta_type == "thinking_delta":
                thinking_text = delta.get("thinking", "")
                if thinking_text:
                    if block_index not in self._thinking_state:
                        self._thinking_state[block_index] = {
                            "thinking": "",
                            "signature": "",
                            "type": "thinking",
                        }
                    self._thinking_state[block_index]["thinking"] = (
                        self._thinking_state[block_index].get("thinking", "")
                        + thinking_text
                    )
                    yield ReasoningDelta(content=thinking_text)
            elif delta_type == "signature_delta":
                signature_chunk = delta.get("signature", "")
                if signature_chunk:
                    if block_index not in self._thinking_state:
                        self._thinking_state[block_index] = {
                            "thinking": "",
                            "signature": "",
                            "type": "thinking",
                        }
                    self._thinking_state[block_index]["signature"] = (
                        self._thinking_state[block_index].get("signature", "")
                        + signature_chunk
                    )
            elif delta_type == "input_json_delta":
                partial_json = delta.get("partial_json", "")
                if partial_json:
                    if block_index not in self._tool_calls:
                        if len(self._tool_calls) >= _MAX_TOOL_CALLS:
                            return
                        self._tool_calls[block_index] = {
                            "id": f"call_{block_index}",
                            "name": "",
                            "arguments": "",
                            "yielded": False,
                        }
                    self._tool_calls[block_index]["arguments"] += partial_json
                    acc.guard_tool_args(
                        len(str(self._tool_calls[block_index]["arguments"]))
                    )
                    if self._tool_calls[block_index]["name"]:
                        yield ToolInputDelta(
                            id=str(self._tool_calls[block_index]["id"]),
                            name=str(self._tool_calls[block_index]["name"]),
                            delta=partial_json,
                        )
            return

        if event_type == "content_block_stop":
            block_index = _content_block_index(event)
            tool_call_state = self._tool_calls.get(block_index)
            if (
                tool_call_state is not None
                and tool_call_state.get("name")
                and not tool_call_state.get("yielded")
            ):
                tool_call_state["yielded"] = True
                arguments_text = str(
                    tool_call_state.get("arguments")
                    or tool_call_state.get("initial_input")
                    or "{}"
                )
                yield ToolInputEnd(
                    id=str(tool_call_state["id"]),
                    name=str(tool_call_state["name"]),
                )
                try:
                    json.loads(arguments_text)
                except json.JSONDecodeError:
                    self._input_error = True
                    tool_call_state["invalid"] = True
                    yield ToolInputError(
                        id=str(tool_call_state["id"]),
                        name=str(tool_call_state["name"]),
                        raw=arguments_text,
                    )
                else:
                    yield _state_to_tool_call(tool_call_state)
            thinking_block = self._thinking_state.get(block_index)
            if thinking_block is not None:
                if thinking_block.get("type") == "thinking":
                    self._final_thinking_blocks.append(
                        {
                            "type": "thinking",
                            "thinking": thinking_block.get("thinking", ""),
                            "signature": thinking_block.get("signature", ""),
                        }
                    )
                elif thinking_block.get("type") == "redacted_thinking":
                    self._final_thinking_blocks.append(
                        {
                            "type": "redacted_thinking",
                            "data": thinking_block.get("data", ""),
                        }
                    )
            return

        if event_type == "message_delta":
            delta = event.get("delta", {})
            if isinstance(delta, dict):
                stop_reason = delta.get("stop_reason")
                if stop_reason:
                    self._stop_reason = stop_reason
            usage = (
                event.get("usage", {}) if isinstance(event.get("usage"), dict) else {}
            )
            if isinstance(usage, dict) and usage.get("output_tokens") is not None:
                try:
                    acc.tokens_output = int(usage["output_tokens"])
                except Exception:
                    log.debug(
                        "ignoring an unparsable output token count", exc_info=True
                    )
            return

        if event_type == "message_stop":
            self.finished = True
            return

        if event_type == "error":
            error_payload = (
                event.get("error", {}) if isinstance(event.get("error"), dict) else {}
            )
            error_type = (
                error_payload.get("type", "error")
                if isinstance(error_payload, dict)
                else "error"
            )
            error_text = (
                error_payload.get("message", "")
                if isinstance(error_payload, dict)
                else ""
            )
            error_detail = (
                f"{error_type}: {error_text}" if error_text else str(error_type)
            )
            log.error("Anthropic stream error event: %s", error_detail)
            self.stopped = True
            yield Error(message=error_detail)
            return

        # ping / unknown -> ignore
        return

    def on_eof(self, acc: StreamAccumulator) -> Iterable[ChatStreamEvent]:
        # message_stop is this protocol's terminal event, so reaching the end of
        # the transport without it means the response was cut short -- observed
        # with a relaying gateway that stalls for many seconds after the
        # thinking block and then closes. Reporting that as a normal end
        # produced a successful turn with no answer, which the user sees as
        # "the thinking stopped and the call just ended".
        recovered = [
            _state_to_tool_call(state)
            for _index, state in sorted(self._tool_calls.items())
            if state.get("name") and not state.get("invalid")
        ]
        if not self.finished:
            detail = (
                f" {len(acc.content)} chars of answer text were recovered."
                if acc.content
                else " No answer text had arrived."
            )
            yield Error(
                message=(
                    "the response stream ended before Anthropic's message_stop "
                    "event, so the answer was cut off part-way - the upstream "
                    f"provider or a relaying gateway closed the connection."
                    f"{detail}"
                ),
                content=acc.content,
                tool_calls=recovered,
                provider_meta=_thinking_provider_meta(self._final_thinking_blocks),
            )
            return
        yield self.build_done(acc)

    def build_done(self, acc: StreamAccumulator) -> Done | Error:
        provider_meta = _thinking_provider_meta(self._final_thinking_blocks)
        final_tool_calls = [
            _state_to_tool_call(tool_call_state)
            for _index, tool_call_state in sorted(self._tool_calls.items())
            if tool_call_state.get("name") and not tool_call_state.get("invalid")
        ]
        # A turn that produced neither answer text nor a tool call is a failure
        # whatever the wire said about ending: reporting it as Done is what
        # leaves the user looking at a blank reply. Two shapes reach here, both
        # observed on a relaying gateway driving Claude Opus 4.8:
        #
        # * stop_reason=max_tokens - the whole budget went into reasoning
        #   (handled by output_limit_error, which names that cause), and
        # * stop_reason=end_turn with a reasoning effort enabled - the model
        #   closes its thinking block announcing the tool call it intends to
        #   make, never emits that tool_use block, and ends the turn. Nothing
        #   is wrong with the transport; there is simply no answer.
        if not acc.content and not final_tool_calls and not self._input_error:
            if self._stop_reason == "max_tokens":
                error = output_limit_error("stop_reason=max_tokens")
            else:
                error = no_answer_error(self._stop_reason or "end_turn")
            # The turn produced no answer, but it did reason. Keep the thinking
            # state so a later turn can still replay it.
            error.provider_meta = provider_meta
            return error
        return Done(
            content=acc.content,
            tool_calls=final_tool_calls,
            tokens_input=acc.tokens_input,
            tokens_output=acc.tokens_output,
            provider_meta=provider_meta,
            cache_read_tokens=acc.cache_read_tokens,
        )

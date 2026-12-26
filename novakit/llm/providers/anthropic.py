"""
Anthropic LLM Provider
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

import aiohttp  # noqa: F401 - kept so tests can patch novakit.llm.providers.anthropic.aiohttp

from novakit.llm.framing import SSEFramer
from novakit.llm.http_provider import HttpProvider
from novakit.llm.policy import StreamPolicy, TransportPolicy
from novakit.llm.provider import RETRY_STATUS_CODES, Done, ToolCall
from novakit.llm.providers.anthropic_format import (  # noqa: F401
    AnthropicMessageFormatter,
    _preserves_thinking,
)
from novakit.llm.providers.anthropic_stream import (
    _AnthropicStreamParser,
    _content_block_index,  # noqa: F401
    _state_to_tool_call,  # noqa: F401
    _thinking_provider_meta,
    _tool_call_parts,  # noqa: F401
)
from novakit.llm.request_hook import run_request_hook, run_session_hook
from novakit.llm.stream_driver import StreamParser
from novakit.llm.tokenizer import normalise_model_id
from novakit.llm.user_agent import default_user_agent

# Re-exported so a single source of truth for the retry policy is observable on
# this module; see tests/test_retry_status_codes.py.
_ = RETRY_STATUS_CODES

log = logging.getLogger(__name__)


# Guard against a model that streams deltas forever without finish_reason
# (observed incident: Qwen3.8-27B-FP8 repetition loop grew RSS to 4-7 GB).
# Exceeding the ceiling aborts the stream with Error (not Done) so the
# agent does not ingest multi-megabyte garbage into message history.
_MAX_STREAM_CONTENT_CHARS = 2_000_000
_MAX_STREAM_TOOL_ARG_CHARS = 1_000_000
# Always bound stalled upstream reads; total is still caller-controlled
# (total=timeout when set, total=None otherwise) so long legitimate
# generations are not capped by an overall deadline.
# aiohttp caps a single SSE line at the stream reader's high-water mark
# (~128 KiB); large events (e.g. a big tool_use payload) exceed it.
_MAX_SSE_LINE_BYTES = 16 * 1024 * 1024

# Ordered longest-prefix-first so substring matching resolves correctly
# (claude-3-5-sonnet must not be caught by claude-3-sonnet).
_MODEL_MAX_OUTPUT_TOKENS = (
    ("claude-3-5-haiku", 8192),
    ("claude-3-5-sonnet", 8192),
    ("claude-3-7-sonnet", 64000),
    ("claude-3-opus", 4096),
    ("claude-3-sonnet", 4096),
    ("claude-3-haiku", 4096),
    ("claude-opus-4", 32000),
    ("claude-sonnet-4", 64000),
    ("claude-haiku-4", 64000),
)
_DEFAULT_MAX_OUTPUT_TOKENS = 8192


# Prompt-cache breakpoint lifetimes Anthropic accepts. 5m is the API default
# (implied by omitting the ttl field); novakit defaults to 1h so conversations
# survive longer pauses between turns without a fresh cache write.
_API_DEFAULT_CACHE_TTL = "5m"
_DEFAULT_CACHE_TTL = "1h"
_CACHE_TTLS = ("5m", "1h")


def _default_max_output_tokens(model: str) -> int:
    normalised = normalise_model_id(model)
    for model_prefix, max_output_tokens in _MODEL_MAX_OUTPUT_TOKENS:
        if model_prefix in normalised:
            return max_output_tokens
    return _DEFAULT_MAX_OUTPUT_TOKENS


class AnthropicProvider(HttpProvider):
    """Anthropic Messages provider over the shared HTTP transport."""

    framer = SSEFramer()
    stream_policy = StreamPolicy(
        line_limit=_MAX_SSE_LINE_BYTES,
        max_content_chars=_MAX_STREAM_CONTENT_CHARS,
        max_tool_arg_chars=_MAX_STREAM_TOOL_ARG_CHARS,
        swallow_cancel=True,
        cancel_keeps_content=False,
    )
    transport_policy = TransportPolicy(
        use_retry=True,
        trust_env=True,
        honor_retry_after=True,
        guard_non_json=True,
        connector_kwargs={"limit": 10, "limit_per_host": 5, "ttl_dns_cache": 300},
    )
    trace_label = "anthropic"

    provider_name: str = "anthropic"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        request_options: dict | None = None,
        timeout_seconds: int = 120,
        anthropic_version: str = "2023-06-01",
        betas: list[str] | None = None,
        max_output_tokens: int | None = None,
        extra_headers: dict | None = None,
        request_hook: str | None = None,
        request_session_hook: str | None = None,
        user_agent: str | None = None,
    ) -> None:
        self.api_key = api_key or ""
        self.base_url = (base_url or "").rstrip("/")
        self.request_options = dict(request_options or {})
        self.timeout_seconds = timeout_seconds
        # A bare SDK request names nobody; this one identifies as novakit.
        # A gateway that fingerprints its clients may need a specific
        # identity; pass user_agent to override the default.
        self._user_agent = (user_agent or "").strip() or default_user_agent()
        self._anthropic_version = anthropic_version
        self._betas = list(betas) if betas else None
        self._max_output_tokens_override = max_output_tokens
        self._extra_headers = dict(extra_headers or {})
        self._request_hook = request_hook
        self._request_session_hook = request_session_hook
        self._formatter = AnthropicMessageFormatter()

    def _endpoint(self) -> str:
        resolved_base_url = self.base_url or "https://api.anthropic.com"
        if resolved_base_url.endswith("/v1"):
            return f"{resolved_base_url}/messages"
        return f"{resolved_base_url}/v1/messages"

    def _build_headers(self, session_id: str | None = None) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": self._anthropic_version,
        }
        if self.api_key:
            headers["x-api-key"] = self.api_key
        if self._betas:
            headers["anthropic-beta"] = ",".join(self._betas)
        if self._extra_headers:
            headers.update(self._extra_headers)
        if self._request_session_hook:
            headers.update(run_session_hook(self._request_session_hook, session_id))
        if self._request_hook:
            headers.update(run_request_hook(self._request_hook, session_id))
        # Written last: config and hooks may add headers, but not this one.
        headers["User-Agent"] = self._user_agent
        return headers

    def _format_tools(self, tools: list[dict] | None) -> list[dict]:
        return self._formatter.format_tools(tools)

    def _replay_thinking_blocks(
        self, get_attr: Callable[[object, str], Any], message: object, model: str | None
    ) -> list[dict]:
        return self._formatter.replay_thinking_blocks(get_attr, message, model)

    def _format_messages(
        self, messages: list, include_thinking: bool = False, model: str | None = None
    ) -> tuple[list[dict], str]:
        return self._formatter.format_messages(
            messages, include_thinking=include_thinking, model=model
        )

    def _build_body(
        self,
        messages: list,
        model: str,
        stream: bool = False,
        tools: list[dict] | None = None,
        temperature: float | None = None,
    ) -> dict:
        options = dict(self.request_options)
        tools_enabled = options.pop("tools", True)
        max_tokens_from_options = options.pop("max_tokens", None)
        # System in options is handled after formatting: message-derived wins when non-empty
        system_from_options = options.pop("system", None)

        # Prompt caching: on by default. Disable via request_options for proxies
        # that reject cache_control (e.g. OpenAI-compatibility layers).
        prompt_caching = options.pop("prompt_caching", True)
        cache_ttl = options.pop("cache_ttl", _DEFAULT_CACHE_TTL)

        # Thinking flag determines whether to replay persisted thinking blocks
        include_thinking = "thinking" in options

        formatted_messages, system_text = self._format_messages(
            messages, include_thinking=include_thinking, model=model
        )

        # Resolve max_output_tokens: request_options -> override -> default table
        if max_tokens_from_options is not None:
            try:
                resolved_max_tokens = int(max_tokens_from_options)
            except Exception:
                resolved_max_tokens = _default_max_output_tokens(model)
        elif self._max_output_tokens_override is not None:
            resolved_max_tokens = int(self._max_output_tokens_override)
        else:
            resolved_max_tokens = _default_max_output_tokens(model)

        body: dict = {}
        if model:
            body["model"] = model
        body["max_tokens"] = resolved_max_tokens
        body["messages"] = formatted_messages

        # System: message-derived wins when non-empty
        if system_text:
            body["system"] = system_text
        elif (isinstance(system_from_options, str) and system_from_options) or (
            isinstance(system_from_options, list) and system_from_options
        ):
            body["system"] = system_from_options

        if stream:
            body["stream"] = True

        # Flatten remaining options (including thinking, etc.)
        body.update(options)
        if temperature is not None:
            body["temperature"] = temperature

        if tools_enabled:
            formatted_tools = self._format_tools(tools)
            # Anthropic rejects "tools": [], so omit the key entirely rather than sending an empty list
            if formatted_tools:
                body["tools"] = formatted_tools
        # when tools_enabled is falsy, send NO tools at all

        if prompt_caching:
            self._apply_cache_control(body, cache_ttl)

        return body

    def _apply_cache_control(self, body: dict, ttl: str) -> None:
        """Mark the cacheable prefix breakpoints for Anthropic prompt caching.

        Anthropic caches nothing unless a ``cache_control`` breakpoint is set.
        Two ephemeral breakpoints are placed (well under the 4-breakpoint cap):
        one on the final system block, which - because the render order is
        tools -> system -> messages - caches the tool schema and the whole
        session-frozen system prompt together; and one on the final message's
        last content block, so the growing conversation history is reused turn
        over turn.

        Args:
            body: Request body, mutated in place; a ``system`` string is
                promoted to a text-block list so the breakpoint can attach.
            ttl: Cache lifetime, ``5m`` (default, omitted from the marker) or
                ``1h``; unrecognised values fall back to the 5-minute default.
        """
        # 5m is the API default (implied by omitting ttl); any other accepted
        # value must be sent explicitly. Unknown values fall back to 5m.
        cache_control: dict = {"type": "ephemeral"}
        if ttl in _CACHE_TTLS and ttl != _API_DEFAULT_CACHE_TTL:
            cache_control["ttl"] = ttl

        system = body.get("system")
        if isinstance(system, str) and system:
            system = [{"type": "text", "text": system}]
            body["system"] = system
        if isinstance(system, list) and system:
            system[-1] = {**system[-1], "cache_control": cache_control}

        messages = body.get("messages")
        if messages:
            last_content = messages[-1].get("content")
            if isinstance(last_content, list) and last_content:
                last_content[-1] = {**last_content[-1], "cache_control": cache_control}

    def _prepare_request(
        self,
        messages: list,
        model: str,
        stream: bool,
        tools: list[dict] | None,
        session_id: str | None,
        reasoning_effort: str | None,
        temperature: float | None = None,
    ) -> tuple[str, dict[str, str], dict]:
        headers = self._build_headers(session_id=session_id)
        if stream:
            headers["Accept"] = "text/event-stream"
        body = self._build_body(
            messages=messages,
            model=model,
            stream=stream,
            tools=tools,
            temperature=temperature,
        )
        return self._endpoint(), headers, body

    def _parse_response(self, data: dict) -> Done:
        content_blocks = data.get("content", [])
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        thinking_blocks: list[dict] = []
        if isinstance(content_blocks, list):
            for block in content_blocks:
                if not isinstance(block, dict):
                    continue
                block_type = block.get("type")
                if block_type == "text":
                    text_parts.append(block.get("text", ""))
                elif block_type == "thinking":
                    thinking_blocks.append(
                        {
                            "type": "thinking",
                            "thinking": block.get("thinking", ""),
                            "signature": block.get("signature", ""),
                        }
                    )
                elif block_type == "redacted_thinking":
                    thinking_blocks.append(
                        {"type": "redacted_thinking", "data": block.get("data", "")}
                    )
                elif block_type == "tool_use":
                    tool_use_id = block.get("id", "")
                    tool_name = block.get("name", "")
                    tool_input = block.get("input", {})
                    if not isinstance(tool_input, dict):
                        tool_input = {}
                    tool_calls.append(
                        ToolCall(
                            id=str(tool_use_id),
                            name=str(tool_name),
                            arguments=json.dumps(tool_input, ensure_ascii=False),
                        )
                    )

        provider_meta = _thinking_provider_meta(thinking_blocks)

        usage = data.get("usage") if isinstance(data, dict) else None
        tokens_input: int | None = None
        tokens_output: int | None = None
        cache_read_tokens: int | None = None
        if isinstance(usage, dict):
            # tokens_input is sum of the three input fields (true prompt cost)
            prompt_tokens = int(usage.get("input_tokens", 0) or 0)
            raw_cache_read = usage.get("cache_read_input_tokens")
            cache_read_tokens = (
                int(raw_cache_read) if raw_cache_read is not None else None
            )
            cache_creation_tokens = int(
                usage.get("cache_creation_input_tokens", 0) or 0
            )
            tokens_input = (
                prompt_tokens + (cache_read_tokens or 0) + cache_creation_tokens
            )
            if usage.get("output_tokens") is not None:
                tokens_output = int(usage["output_tokens"])

        return Done(
            content="".join(text_parts),
            tool_calls=tool_calls,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            provider_meta=provider_meta,
            cache_read_tokens=cache_read_tokens,
        )

    def _new_parser(self, model: str) -> StreamParser:
        return _AnthropicStreamParser()

    async def count_tokens(self, text: str, model: str | None = None) -> int:
        """Roughly estimate Anthropic token usage.

        Args:
            text: Text to estimate.
            model: Accepted for interface compatibility, unused.

        Returns:
            Estimated token count.
        """
        chinese_chars = sum(
            1 for character in text if "\u4e00" <= character <= "\u9fff"
        )
        other_chars = len(text) - chinese_chars
        return int(chinese_chars / 2 + other_chars / 4)

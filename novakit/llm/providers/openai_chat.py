"""
OpenAI LLM Provider
"""

from __future__ import annotations

import logging
from typing import Any

import aiohttp  # noqa: F401 - kept so tests can patch novakit.llm.providers.openai_chat.aiohttp

from novakit.llm.framing import SSEFramer
from novakit.llm.http_provider import HttpProvider
from novakit.llm.policy import StreamPolicy, TransportPolicy
from novakit.llm.provider import RETRY_STATUS_CODES, Done, ToolCall
from novakit.llm.providers.openai_chat_format import ChatMessageFormatter
from novakit.llm.providers.openai_chat_stream import (
    _cached_tokens_from_usage,
    _OpenAIChatStreamParser,
)
from novakit.llm.reasoning import apply_effort
from novakit.llm.request_hook import run_request_hook, run_session_hook
from novakit.llm.stream_driver import StreamParser
from novakit.llm.user_agent import default_user_agent

# Re-exported so the retry policy stays single-sourced; see
# tests/test_retry_status_codes.py.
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


class OpenAIProvider(HttpProvider):
    """OpenAI Chat Completions provider over the shared HTTP transport."""

    framer = SSEFramer(
        decode_errors="strict",
        skip_event_lines=False,
        require_prefix_space=True,
        done_before_unwrap=True,
    )
    stream_policy = StreamPolicy(
        line_limit=None,
        max_content_chars=_MAX_STREAM_CONTENT_CHARS,
        max_tool_arg_chars=_MAX_STREAM_TOOL_ARG_CHARS,
        swallow_cancel=True,
        cancel_keeps_content=False,
    )
    transport_policy = TransportPolicy(
        use_retry=True,
        trust_env=True,
        honor_retry_after=False,
        guard_non_json=True,
        connector_kwargs={"limit": 10, "limit_per_host": 5, "ttl_dns_cache": 300},
    )
    trace_label = "openai-chat"

    provider_name: str = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        request_options: dict | None = None,
        timeout_seconds: int = 120,
        reasoning_field: str = "reasoning_content",
        extra_headers: dict | None = None,
        request_hook: str | None = None,
        request_session_hook: str | None = None,
        default_reasoning_effort: str | None = None,
        user_agent: str | None = None,
    ) -> None:
        self.api_key = api_key or ""
        self.base_url = (base_url or "").rstrip("/")
        self.request_options = dict(request_options or {})
        self.timeout_seconds = timeout_seconds
        self._reasoning_field = reasoning_field
        # A bare SDK request names nobody; this one identifies as novakit.
        # A gateway that fingerprints its clients may need a specific
        # identity; pass user_agent to override the default.
        self._user_agent = (user_agent or "").strip() or default_user_agent()
        self._extra_headers = dict(extra_headers or {})
        self._request_hook = request_hook
        self._request_session_hook = request_session_hook
        self._default_reasoning_effort = default_reasoning_effort
        self._formatter = ChatMessageFormatter()

    def _build_headers(self, session_id: str | None = None) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self._extra_headers:
            headers.update(self._extra_headers)
        if self._request_session_hook:
            headers.update(run_session_hook(self._request_session_hook, session_id))
        if self._request_hook:
            headers.update(run_request_hook(self._request_hook, session_id))
        # Written last: config and hooks may add headers, but not this one.
        headers["User-Agent"] = self._user_agent
        return headers

    def _build_body(
        self,
        messages: list,
        model: str,
        stream: bool = False,
        tools: list[dict] | None = None,
        session_id: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
    ) -> dict:
        body: dict[str, Any] = {"messages": messages}
        if model:
            body["model"] = model
        if stream:
            body["stream"] = True

        opts = dict(self.request_options)
        config_tools = opts.pop("tools", True)
        # Prompt caching on by default. Disable via request_options for gateways
        # that reject the unknown prompt_cache_key field (many OpenAI-compatible
        # proxies do); the official OpenAI Chat Completions API honours it.
        prompt_caching = opts.pop("prompt_caching", True)
        body.update(opts)
        if temperature is not None:
            body["temperature"] = temperature

        # The per-turn selection, falling back to the configured default: a level
        # in config.json is what to use when nothing was picked, not a ceiling
        # that overrules an explicit pick.
        apply_effort(
            body,
            reasoning_effort or self._default_reasoning_effort,
            "openai-compatible",
        )

        if config_tools:
            if tools:
                body["tools"] = tools
        else:
            body["tools"] = []

        # A stable per-session cache key routes each session's requests so its
        # shared prefix (system + tools) reuses the prompt cache. Sub-agents are
        # independent sessions and partition naturally by their own id. Set last
        # so request_options can never clobber it.
        if prompt_caching and session_id:
            body["prompt_cache_key"] = session_id
        return body

    @staticmethod
    def _normalize_tool_call(tool_call: dict) -> dict:
        return ChatMessageFormatter.normalize_tool_call(tool_call)

    def _format_messages(self, messages: list) -> list[dict]:
        return self._formatter.format_messages(messages, self._reasoning_field)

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
        formatted_messages = self._format_messages(messages)
        headers = self._build_headers(session_id=session_id)
        # Same body on both paths. The streaming request used to withhold this
        # value, an accident carried over from before the two paths shared
        # `_build_body`; a configured default has always ridden the stream, so
        # nothing about `stream: true` keeps the field out.
        body = self._build_body(
            messages=formatted_messages,
            model=model,
            stream=stream,
            tools=tools,
            session_id=session_id,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
        )
        url = f"{self.base_url}/chat/completions"
        return url, headers, body

    def _parse_response(self, data: dict) -> Done:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return Done(content="", tool_calls=[])
        choice = choices[0]
        msg = choice.get("message", {})

        tool_calls = []
        if isinstance(msg.get("tool_calls"), list):
            for tc in msg["tool_calls"]:
                tool_calls.append(
                    ToolCall(
                        id=tc.get("id", ""),
                        name=tc.get("function", {}).get("name", ""),
                        arguments=tc.get("function", {}).get("arguments", ""),
                    )
                )

        usage = data.get("usage") if isinstance(data, dict) else None
        cache_read_tokens = _cached_tokens_from_usage(usage)
        return Done(
            content=msg.get("content", ""),
            tool_calls=tool_calls,
            tokens_input=(usage or {}).get("prompt_tokens"),
            tokens_output=(usage or {}).get("completion_tokens"),
            cache_read_tokens=cache_read_tokens,
        )

    def _new_parser(self, model: str) -> StreamParser:
        return _OpenAIChatStreamParser(self._reasoning_field)

    async def count_tokens(self, text: str, model: str | None = None) -> int:
        """Roughly estimate Chat Completions token usage.

        Args:
            text: Text to estimate.
            model: Accepted for interface compatibility, unused.

        Returns:
            Estimated token count.
        """
        chinese_chars = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
        other_chars = len(text) - chinese_chars
        return int(chinese_chars / 2 + other_chars / 4)

"""OpenAI Responses provider over the shared HTTP transport."""

from __future__ import annotations

import logging

import aiohttp  # noqa: F401 - kept so tests can patch novakit.llm.providers.openai_responses.aiohttp

from novakit.llm.framing import SSEFramer
from novakit.llm.http_provider import HttpProvider
from novakit.llm.policy import StreamPolicy, TransportPolicy
from novakit.llm.provider import (
    PROVIDER_TYPE_OPENAI_RESPONSE,
    RETRY_STATUS_CODES,
    Done,
    Error,
)
from novakit.llm.providers.openai_responses_format import ResponsesMessageFormatter
from novakit.llm.providers.openai_responses_stream import (
    _collect_tool_calls,  # noqa: F401
    _ResponsesStreamParser,
    build_partial_error,
    describe_server_failure,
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
# aiohttp caps a single SSE line at the stream reader's high-water mark
# (~128 KiB) and raises LineTooLong beyond it. The Responses stream sends the
# whole response (all output items, usage, tool calls) as ONE `response.completed`
# line, which routinely exceeds that. Read lines with an explicit, larger cap.
_MAX_SSE_LINE_BYTES = 16 * 1024 * 1024


class OpenAIResponsesProvider(HttpProvider):
    """OpenAI Responses provider over the shared HTTP transport."""

    framer = SSEFramer(decode_errors="replace")
    stream_policy = StreamPolicy(
        line_limit=_MAX_SSE_LINE_BYTES,
        max_content_chars=_MAX_STREAM_CONTENT_CHARS,
        max_tool_arg_chars=_MAX_STREAM_TOOL_ARG_CHARS,
        swallow_cancel=False,
        cancel_keeps_content=False,
    )
    transport_policy = TransportPolicy(
        use_retry=True,
        trust_env=True,
        honor_retry_after=False,
        guard_non_json=False,
        connector_kwargs={"limit": 10, "limit_per_host": 5, "ttl_dns_cache": 300},
    )
    trace_label = PROVIDER_TYPE_OPENAI_RESPONSE

    provider_name: str = PROVIDER_TYPE_OPENAI_RESPONSE

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        request_options: dict | None = None,
        timeout_seconds: int = 120,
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
        # A bare SDK request names nobody; this one identifies as novakit.
        # A gateway that fingerprints its clients may need a specific
        # identity; pass user_agent to override the default.
        self._user_agent = (user_agent or "").strip() or default_user_agent()
        self._extra_headers = dict(extra_headers or {})
        self._request_hook = request_hook
        self._request_session_hook = request_session_hook
        self._default_reasoning_effort = default_reasoning_effort
        self._formatter = ResponsesMessageFormatter()

    def _build_headers(self, session_id: str | None = None) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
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

    def _format_input(self, messages: list) -> list | str:
        return self._formatter.format_input(messages)

    def _build_body(
        self,
        input_data: list | str,
        model: str,
        stream: bool = False,
        tools: list[dict] | None = None,
        session_id: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float | None = None,
    ) -> dict:
        body: dict = {"model": model, "input": input_data}
        if stream:
            body["stream"] = True

        # A stable per-session cache key routes each session's requests to the
        # same backend so its shared prefix (instructions + tools) reuses the
        # prompt cache. Sub-agents are independent sessions and partition
        # naturally by their own id.
        if session_id:
            body["prompt_cache_key"] = session_id

        opts = dict(self.request_options)
        # Allow per-model overrides like temperature etc. (strip tools flag)
        opts.pop("tools", None)
        body.update(opts)
        if temperature is not None:
            body["temperature"] = temperature

        # Responses tools: flat {type:"function", name, description, parameters}
        if tools:
            responses_tools = []
            for tool in tools:
                func = tool.get("function", tool)
                name = func.get("name", "")
                if not name:
                    continue
                responses_tools.append(
                    {
                        "type": "function",
                        "name": name,
                        "description": func.get("description", ""),
                        "parameters": func.get(
                            "parameters", {"type": "object", "properties": {}}
                        ),
                    }
                )
            if responses_tools:
                body["tools"] = responses_tools

        # The Responses API nests the level under `reasoning`; it has no flat
        # `reasoning_effort`, and sending one is a 400 rather than a shrug. The
        # per-turn selection wins, falling back to the configured default, which
        # is the same precedence the Chat Completions path uses.
        apply_effort(
            body,
            reasoning_effort or self._default_reasoning_effort,
            PROVIDER_TYPE_OPENAI_RESPONSE,
        )
        return body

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
        input_data = self._format_input(messages)
        body = self._build_body(
            input_data,
            model,
            stream=stream,
            tools=tools,
            session_id=session_id,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
        )
        headers = self._build_headers(session_id=session_id)
        if stream:
            headers["Accept"] = "text/event-stream"
        return f"{self.base_url}/responses", headers, body

    def _parse_response(self, data: dict) -> Done:
        return self._parse_output_to_done(data)

    def _new_parser(self, model: str) -> StreamParser:
        return _ResponsesStreamParser(self)

    def _parse_output_to_done(self, response_body: dict) -> Done:
        return self._formatter.parse_output_to_done(response_body)

    def _partial_error(
        self,
        reason: object,
        content: str,
        tool_calls_by_index: dict[int, dict],
    ) -> Error:
        return build_partial_error(reason, content, tool_calls_by_index)

    @staticmethod
    def _server_failure(event_type: str, event: dict) -> str:
        return describe_server_failure(event_type, event)

    async def count_tokens(self, text: str, model: str | None = None) -> int:
        """Roughly estimate Responses token usage.

        Args:
            text: Text to estimate.
            model: Accepted for interface compatibility, unused.

        Returns:
            Estimated token count.
        """
        chinese_chars = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
        other_chars = len(text) - chinese_chars
        return int(chinese_chars / 2 + other_chars / 4)

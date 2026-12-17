"""Input formatting and non-streaming output parsing for OpenAI Responses."""

from __future__ import annotations

import json
import logging

from novakit.llm.images import image_data_url
from novakit.llm.provider import Done, ToolCall

log = logging.getLogger("novakit.llm.providers.openai_responses")


class ResponsesMessageFormatter:
    """Format host messages for, and parse output of, the Responses API."""

    def format_input(self, messages: list) -> list | str:
        # Responses API: input can be string or array. We always use array for conversation history.
        result: list[dict] = []
        for msg in messages:
            role = (
                msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", None)
            )
            content = (
                msg.get("content")
                if isinstance(msg, dict)
                else getattr(msg, "content", None)
            )
            images = (
                msg.get("images")
                if isinstance(msg, dict)
                else getattr(msg, "images", None)
            )
            tool_calls = (
                msg.get("tool_calls")
                if isinstance(msg, dict)
                else getattr(msg, "tool_calls", None)
            )
            tool_call_id = (
                msg.get("tool_call_id")
                if isinstance(msg, dict)
                else getattr(msg, "tool_call_id", None)
            )

            if role is None:
                continue

            # Tool result -> function_call_output
            if role == "tool" and tool_call_id:
                # `output` takes text/image/file parts, so a tool that read an
                # image can show it to the model. Passing text alone left the
                # model blind to everything the tool had just looked at.
                if images:
                    output: object = [
                        {"type": "input_text", "text": content or ""},
                        *(
                            {
                                "type": "input_image",
                                "image_url": image_data_url(img),
                            }
                            for img in images
                        ),
                    ]
                else:
                    output = content or ""
                result.append(
                    {
                        "type": "function_call_output",
                        "call_id": tool_call_id,
                        "output": output,
                    }
                )
                continue

            # Assistant with tool_calls -> emit function_call items
            if role == "assistant" and tool_calls:
                # If assistant has text content, emit it as message first
                if content:
                    result.append({"role": "assistant", "content": content})
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    # tc may be {id, name, arguments} or {id, function:{name,arguments}}
                    tc_id = tc.get("id", "")
                    func = tc.get("function", {})
                    if isinstance(func, dict) and func:
                        name = func.get("name", tc.get("name", ""))
                        args = func.get("arguments", tc.get("arguments", ""))
                    else:
                        name = tc.get("name", "")
                        args = tc.get("arguments", "")
                    result.append(
                        {
                            "type": "function_call",
                            "call_id": tc_id,
                            "name": name,
                            "arguments": args
                            if isinstance(args, str)
                            else json.dumps(args, ensure_ascii=False),
                        }
                    )
                continue

            # Regular message (system/user/assistant)
            if images:
                # Responses API supports image input via content parts
                content_parts = [{"type": "input_text", "text": content or ""}]
                for img in images:
                    content_parts.append(
                        {
                            "type": "input_image",
                            "image_url": image_data_url(img),
                        }
                    )
                result.append({"role": role, "content": content_parts})
            else:
                result.append({"role": role, "content": content or ""})

        # If single user message, Zen also accepts string input; keep array for consistency
        return result

    def parse_output_to_done(self, response_body: dict) -> Done:
        output = (
            response_body.get("output", []) if isinstance(response_body, dict) else []
        )
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for item in output:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "message":
                for part in item.get("content", []):
                    if isinstance(part, dict) and part.get("type") == "output_text":
                        text_parts.append(part.get("text", ""))
            elif item_type == "function_call":
                raw_args = item.get("arguments", "{}")
                if raw_args is None:
                    raw_args = "{}"
                tool_calls.append(
                    ToolCall(
                        id=str(item.get("call_id") or item.get("id") or ""),
                        name=item.get("name", ""),
                        arguments=(raw_args or "{}")
                        if isinstance(raw_args, str)
                        else json.dumps(raw_args, ensure_ascii=False),
                    )
                )
            # reasoning type is ignored (encrypted)

        content = "".join(text_parts)
        usage = (
            response_body.get("usage", {}) if isinstance(response_body, dict) else {}
        )
        input_details = (
            usage.get("input_tokens_details", {}) if isinstance(usage, dict) else {}
        )
        cached = (
            input_details.get("cached_tokens")
            if isinstance(input_details, dict)
            else None
        )
        return Done(
            content=content,
            tool_calls=tool_calls,
            tokens_input=usage.get("input_tokens"),
            tokens_output=usage.get("output_tokens"),
            cache_read_tokens=int(cached) if cached is not None else None,
        )

"""Message formatting for OpenAI Chat Completions requests."""

from __future__ import annotations

import logging
from typing import Any

from novakit.llm.images import image_data_url

log = logging.getLogger("novakit.llm.providers.openai_chat")


class ChatMessageFormatter:
    """Format host messages into Chat Completions shapes."""

    @staticmethod
    def normalize_tool_call(tool_call: dict) -> dict:
        if not isinstance(tool_call, dict):
            return tool_call

        function = tool_call.get("function")
        if isinstance(function, dict):
            return {
                "id": tool_call.get("id", ""),
                "type": tool_call.get("type", "function"),
                "function": {
                    "name": function.get("name", ""),
                    "arguments": function.get("arguments", ""),
                },
            }

        return {
            "id": tool_call.get("id", ""),
            "type": "function",
            "function": {
                "name": tool_call.get("name", ""),
                "arguments": tool_call.get("arguments", ""),
            },
        }

    def format_messages(self, messages: list, reasoning_field: str) -> list[dict]:
        def get_attr(message: object, key: str) -> Any:
            if isinstance(message, dict):
                return message.get(key)
            return getattr(message, key, None)

        result = []
        tool_name_by_id: dict[str, str] = {}

        for msg in messages:
            role = get_attr(msg, "role")
            content = get_attr(msg, "content")
            images = get_attr(msg, "images")
            if role is None:
                continue

            if images:
                image_parts = [
                    {
                        "type": "image_url",
                        "image_url": {"url": image_data_url(img)},
                    }
                    for img in images
                ]
                if role == "user":
                    m = {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": content or ""},
                            *image_parts,
                        ],
                    }
                    trailing = []
                else:
                    # Only a user turn may carry image parts. Rewriting a tool
                    # message's role orphans the assistant's tool_call and the
                    # provider rejects the whole request with 400. Answer the
                    # call with its text, then hand the image over in a user
                    # turn of its own.
                    m = {"role": role, "content": content or ""}
                    trailing = [{"role": "user", "content": image_parts}]
            else:
                m = {"role": role, "content": content or ""}
                trailing = []

            if role == "assistant":
                rc = getattr(msg, reasoning_field, None) or get_attr(
                    msg, reasoning_field
                )
                # DeepSeek thinking mode requires every assistant message in
                # history to carry this key (empty string is acceptable), else 400
                m["reasoning_content"] = rc or ""

            name = get_attr(msg, "name")
            if name:
                m["name"] = name

            tool_calls = get_attr(msg, "tool_calls")
            if tool_calls:
                normalized_tool_calls = [
                    self.normalize_tool_call(tc)
                    for tc in tool_calls
                    if isinstance(tc, dict)
                ]
                if normalized_tool_calls:
                    m["tool_calls"] = normalized_tool_calls
                    for tc in normalized_tool_calls:
                        tool_id = tc.get("id")
                        tool_name = tc.get("function", {}).get("name")
                        if tool_id and tool_name:
                            tool_name_by_id[tool_id] = tool_name

            tool_call_id = get_attr(msg, "tool_call_id")
            if tool_call_id:
                m["tool_call_id"] = tool_call_id
                if role == "tool" and "name" not in m:
                    tool_name = tool_name_by_id.get(tool_call_id)
                    if tool_name:
                        m["name"] = tool_name

            result.append(m)
            result.extend(trailing)
        return result

"""Message and tool formatting for the Anthropic Messages API."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any

from novakit.llm.images import parse_image_ref
from novakit.llm.providers.anthropic_stream import _tool_call_parts

log = logging.getLogger("novakit.llm.providers.anthropic")


# Families that gained "preserve prior-turn thinking blocks" behaviour, and the
# (major, minor) version at which each gained it. Below this the model strips
# older thinking blocks server-side, so only the latest turn is worth replaying.
_THINKING_PRESERVED_FROM = {"opus": (4, 5), "sonnet": (4, 5)}
_THINKING_MODEL_RE = re.compile(
    r"claude-(opus|sonnet|haiku)-(\d+)(?:-(\d{1,2})(?=-|$))?"
)


def _preserves_thinking(model: str | None) -> bool:
    """Whether the model keeps prior-turn thinking blocks in context by default.

    Claude Opus 4.5+ and Sonnet 4.5+ retain thinking blocks from earlier
    assistant turns; every Haiku and the Claude 3.x line, plus Opus/Sonnet
    before 4.5, strip them. On a retaining model the whole history's thinking
    must be replayed each turn so the cached prefix stays byte-stable; on the
    others replaying only the latest turn matches what the server keeps.

    Args:
        model: Model id, optionally provider-prefixed (e.g. ``anthropic/...``).

    Returns:
        True when the model preserves prior-turn thinking blocks.
    """
    if not model:
        return False
    match = _THINKING_MODEL_RE.search(str(model).rsplit("/", 1)[-1].lower())
    if not match:
        return False
    family, major, minor = match.group(1), int(match.group(2)), int(match.group(3) or 0)
    threshold = _THINKING_PRESERVED_FROM.get(family)
    return threshold is not None and (major, minor) >= threshold


class AnthropicMessageFormatter:
    """Format host messages and tool schemas into Anthropic Messages shapes."""

    def format_tools(self, tools: list[dict] | None) -> list[dict]:
        if not tools:
            return []
        anthropic_tools: list[dict] = []
        for tool_schema in tools:
            if not isinstance(tool_schema, dict):
                continue
            # Accept nested {"type":"function","function":{...}} and flat {...}
            function_payload = (
                tool_schema.get("function")
                if isinstance(tool_schema.get("function"), dict)
                else tool_schema
            )
            tool_name = (
                function_payload.get("name", "")
                if isinstance(function_payload, dict)
                else ""
            )
            if not tool_name:
                continue
            description = (
                function_payload.get("description", "")
                if isinstance(function_payload, dict)
                else ""
            )
            input_schema = None
            if isinstance(function_payload, dict):
                if "input_schema" in function_payload:
                    input_schema = function_payload["input_schema"]
                elif "parameters" in function_payload:
                    input_schema = function_payload["parameters"]
            if not isinstance(input_schema, dict):
                input_schema = {"type": "object", "properties": {}}
            anthropic_tools.append(
                {
                    "name": tool_name,
                    "description": description,
                    "input_schema": input_schema,
                }
            )
        return anthropic_tools

    def replay_thinking_blocks(
        self, get_attr: Callable[[object, str], Any], message: object, model: str | None
    ) -> list[dict]:
        message_model = get_attr(message, "model")
        if message_model and model and str(message_model) != str(model):
            log.debug(
                "Skipping thinking replay: message model %s differs from request model %s",
                message_model,
                model,
            )
            return []

        provider_meta = get_attr(message, "provider_meta")
        if not isinstance(provider_meta, dict):
            return []

        blocks: list[dict] = []
        signature = provider_meta.get("thinking_signature")
        if isinstance(signature, str) and signature:
            # The signature is over the thinking text, which lives in reasoning_content.
            # An empty text is still a valid signed block, so the signature - not the
            # text - decides whether the block is sent.
            reasoning_content = get_attr(message, "reasoning_content")
            blocks.append(
                {
                    "type": "thinking",
                    "thinking": reasoning_content or "",
                    "signature": signature,
                }
            )

        redacted_entries = provider_meta.get("redacted_thinking")
        if isinstance(redacted_entries, list):
            for redacted_entry in redacted_entries:
                if redacted_entry:
                    blocks.append(
                        {"type": "redacted_thinking", "data": str(redacted_entry)}
                    )
        return blocks

    def format_messages(
        self, messages: list, include_thinking: bool = False, model: str | None = None
    ) -> tuple[list[dict], str]:
        def get_attr(message: object, key: str) -> Any:
            if isinstance(message, dict):
                return message.get(key)
            return getattr(message, key, None)

        # Pre-pass: collect ids for pair integrity
        resolved_ids: set[str] = set()
        declared_ids: set[str] = set()
        for message in messages:
            role = get_attr(message, "role")
            if role == "tool":
                tool_use_id = get_attr(message, "tool_call_id")
                if tool_use_id:
                    resolved_ids.add(str(tool_use_id))
            elif role == "assistant":
                message_tool_calls = get_attr(message, "tool_calls")
                if isinstance(message_tool_calls, list):
                    for tool_call in message_tool_calls:
                        tool_call_fields = _tool_call_parts(tool_call)
                        if tool_call_fields and tool_call_fields[0]:
                            declared_ids.add(tool_call_fields[0])

        # Identify the last assistant message by position for thinking replay
        last_assistant_index: int | None = None
        for message_index, message in enumerate(messages):
            if get_attr(message, "role") == "assistant":
                last_assistant_index = message_index

        # Models that retain prior-turn thinking need every assistant turn's
        # blocks replayed so the cached prefix stays byte-stable; the rest only
        # need the latest turn, which is all the server keeps anyway.
        replay_all_thinking = _preserves_thinking(model)

        system_parts: list[str] = []
        converted_messages: list[dict] = []

        for message_index, message in enumerate(messages):
            role = get_attr(message, "role")
            content = get_attr(message, "content")
            images = get_attr(message, "images")
            tool_calls = get_attr(message, "tool_calls")
            tool_call_id = get_attr(message, "tool_call_id")
            if role is None:
                continue

            if role == "system":
                text = content or ""
                if text:
                    system_parts.append(str(text))
                continue

            if role == "user":
                blocks: list[dict] = []
                if content:
                    blocks.append({"type": "text", "text": str(content)})
                if images:
                    for image_ref in images:
                        media_type, data = parse_image_ref(image_ref)
                        blocks.append(
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": data,
                                },
                            }
                        )
                if blocks:
                    converted_messages.append({"role": "user", "content": blocks})
                continue

            if role == "assistant":
                blocks = []
                # Replay thinking for every assistant turn on retaining models
                # (Opus/Sonnet 4.5+) to keep the cached prefix stable; on older
                # models replay only the latest turn, since the server strips
                # the rest and sending them would just burn input tokens.
                if include_thinking and (
                    replay_all_thinking or message_index == last_assistant_index
                ):
                    blocks.extend(self.replay_thinking_blocks(get_attr, message, model))

                if content:
                    blocks.append({"type": "text", "text": str(content)})

                if isinstance(tool_calls, list):
                    for tool_call in tool_calls:
                        tool_call_fields = _tool_call_parts(tool_call)
                        if tool_call_fields is None:
                            continue
                        tool_use_id, tool_name, tool_arguments = tool_call_fields
                        if not tool_name:
                            continue
                        if tool_use_id not in resolved_ids:
                            log.debug(
                                "Dropping tool_use %s not in resolved_ids", tool_use_id
                            )
                            continue
                        # tool_use.input must be an object; history carries arguments as a JSON string
                        tool_input: dict = {}
                        if tool_arguments:
                            try:
                                parsed = json.loads(tool_arguments)
                            except json.JSONDecodeError:
                                log.warning(
                                    "Tool %s arguments is not valid JSON, using {}",
                                    tool_name,
                                )
                            else:
                                if isinstance(parsed, dict):
                                    tool_input = parsed
                                else:
                                    log.warning(
                                        "Tool %s arguments is not an object, using {}",
                                        tool_name,
                                    )
                        blocks.append(
                            {
                                "type": "tool_use",
                                "id": str(tool_use_id),
                                "name": str(tool_name),
                                "input": tool_input,
                            }
                        )
                if blocks:
                    converted_messages.append({"role": "assistant", "content": blocks})
                continue

            if role == "tool":
                tool_use_id = str(tool_call_id) if tool_call_id else ""
                if not tool_use_id:
                    continue
                if tool_use_id not in declared_ids:
                    log.debug(
                        "Dropping tool_result %s not in declared_ids", tool_use_id
                    )
                    continue
                tool_result_content: list[dict] = []
                text = content if content else "(no output)"
                tool_result_content.append({"type": "text", "text": str(text)})
                if images:
                    for image_ref in images:
                        media_type, data = parse_image_ref(image_ref)
                        tool_result_content.append(
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": data,
                                },
                            }
                        )
                converted_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_use_id,
                                "content": tool_result_content,
                            }
                        ],
                    }
                )
                continue

            # Unknown role: treat as user text
            blocks = []
            if content:
                blocks.append({"type": "text", "text": str(content)})
            if blocks:
                converted_messages.append({"role": "user", "content": blocks})

        # Anthropic requires the first message to have role user, but a host's
        # compaction may write its summary as an assistant message so
        # after compaction the history starts with assistant. Convert that
        # leading assistant into a user message instead of dropping it.
        dropped_tool_use_ids: set[str] = set()
        while converted_messages and converted_messages[0]["role"] == "assistant":
            leading_message = converted_messages[0]
            content_blocks = leading_message.get("content", [])
            content_blocks = [
                block
                for block in content_blocks
                if block.get("type") not in ("thinking", "redacted_thinking")
            ]
            leading_message["content"] = content_blocks
            if not content_blocks:
                converted_messages.pop(0)
                continue
            has_tool_use = any(
                block.get("type") == "tool_use" for block in content_blocks
            )
            if has_tool_use:
                for block in content_blocks:
                    if block.get("type") == "tool_use" and block.get("id"):
                        dropped_tool_use_ids.add(str(block["id"]))
                converted_messages.pop(0)
                continue
            leading_message["role"] = "user"
            break

        if dropped_tool_use_ids:
            for converted in converted_messages:
                content_blocks = converted.get("content", [])
                filtered_blocks = [
                    block
                    for block in content_blocks
                    if not (
                        block.get("type") == "tool_result"
                        and str(block.get("tool_use_id", "")) in dropped_tool_use_ids
                    )
                ]
                converted["content"] = filtered_blocks
            converted_messages = [
                converted for converted in converted_messages if converted["content"]
            ]

        # Merge consecutive same-role messages by concatenating block lists.
        # Mandatory: Anthropic requires strictly alternating user/assistant roles.
        merged_messages: list[dict] = []
        for converted in converted_messages:
            if merged_messages and merged_messages[-1]["role"] == converted["role"]:
                merged_messages[-1]["content"].extend(converted["content"])
            else:
                merged_messages.append(
                    {"role": converted["role"], "content": list(converted["content"])}
                )

        # Anthropic requires tool_result blocks at the beginning of a user message
        for converted in merged_messages:
            if converted["role"] == "user":
                leading_tool_results = [
                    block
                    for block in converted["content"]
                    if block.get("type") == "tool_result"
                ]
                trailing_blocks = [
                    block
                    for block in converted["content"]
                    if block.get("type") != "tool_result"
                ]
                if leading_tool_results and trailing_blocks:
                    converted["content"] = leading_tool_results + trailing_blocks

        # Drop messages whose block list ended up empty
        merged_messages = [
            converted for converted in merged_messages if converted["content"]
        ]

        # On the final message, if it is assistant, right-strip trailing whitespace
        if merged_messages and merged_messages[-1]["role"] == "assistant":
            content_blocks = merged_messages[-1]["content"]
            # Find last text block
            for block_position in range(len(content_blocks) - 1, -1, -1):
                block = content_blocks[block_position]
                if block.get("type") == "text" and isinstance(block.get("text"), str):
                    stripped = block["text"].rstrip()
                    if stripped:
                        block["text"] = stripped
                    else:
                        content_blocks.pop(block_position)
                    break

        system_text = "\n\n".join(system_parts)
        return merged_messages, system_text

"""Primitives shared by tool-call execution and nested-call forwarding."""

from __future__ import annotations

import inspect
import json
import logging
from enum import Enum
from typing import Any

from novakit.llm import ToolCall, ToolResult
from novakit.llm.images import downscale_image
from novakit.tools.registry import Tool

log = logging.getLogger(__name__)

# Upper bound for payload excerpts in logs. Tool arguments and results may
# carry secrets or user text, so they are only ever logged at DEBUG and
# truncated; INFO keeps the tool name, elapsed time, and success flag.
PREVIEW_CHARS = 200

CANCELLED_TOOL_CONTENT = "Tool call cancelled by user."

# Rejected by the user at the approval prompt. The tool never ran; this is the
# synthetic result the model receives so it can respond to the rejection instead
# of staring at an unanswered tool call. Wording matters: a model that sees a
# bare "rejected" often retries the same call, so the message says not to.
REJECTED_TOOL_CONTENT = (
    "Tool call rejected by user. Do not retry this call; choose another "
    "approach or ask the user."
)


class ToolOutcome(Enum):
    """Why a tool-invocation loop stopped."""

    COMPLETED = "completed"
    STOPPED = "stopped"
    NEEDS_INPUT = "needs_input"


def parse_tool_arguments(arguments_text: str | dict[str, Any]) -> dict:
    """Parse raw tool arguments into a dict.

    Args:
        arguments_text: JSON argument text or an already parsed dict.

    Returns:
        Parsed argument dict.

    Raises:
        ValueError: When the text is not valid JSON.
    """
    if isinstance(arguments_text, dict):
        return arguments_text
    try:
        return json.loads(arguments_text)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in tool call arguments: {arguments_text!r}\n"
            f"Parse error: {error}"
        ) from error


def has_parsable_arguments(tool_call: ToolCall) -> bool:
    """Whether a tool call can be executed at all.

    A model that streams malformed JSON would otherwise take the whole turn down
    with a parse error, so such calls are dropped before execution starts.
    """
    arguments_text = arguments_of(tool_call)
    if not isinstance(arguments_text, str):
        return True
    try:
        json.loads(arguments_text)
        return True
    except json.JSONDecodeError:
        return False


def normalize_tool_result(raw: object) -> ToolResult:
    """Coerce a tool return value into a ToolResult."""
    if isinstance(raw, ToolResult):
        return raw
    if isinstance(raw, str):
        return ToolResult(content=raw)
    if raw is None:
        return ToolResult(content="")
    if isinstance(raw, (dict, list)):
        return ToolResult(content=json.dumps(raw, ensure_ascii=False, default=str))
    return ToolResult(content=str(raw))


def truncate(value: object, limit: int = PREVIEW_CHARS) -> str:
    """Render at most ``limit`` characters of a payload for a log line."""
    text = value if isinstance(value, str) else repr(value)
    if len(text) > limit:
        return text[:limit] + "..."
    return text


def name_of(tool_call: ToolCall) -> str:
    """Return the tool name, tolerating a malformed call object."""
    return tool_call.name if hasattr(tool_call, "name") else str(tool_call)


def id_of(tool_call: ToolCall) -> str:
    """Return the tool call id, tolerating a malformed call object."""
    return tool_call.id if hasattr(tool_call, "id") else str(tool_call)


def downscale_all(refs: list[str]) -> list[str]:
    """Downscale every image a tool returned, keeping the order."""
    return [downscale_image(ref) for ref in refs]


def arguments_of(tool_call: ToolCall) -> str | dict[str, Any]:
    """Return raw argument text or mapping, defaulting to an empty dict."""
    return tool_call.arguments if hasattr(tool_call, "arguments") else "{}"


def drop_unknown_arguments(registered_tool: Tool, arguments: dict) -> None:
    """Drop model-supplied arguments the function cannot accept.

    Functions with ``**kwargs`` keep everything; otherwise anything
    outside the signature (minus the runtime-injected names, which are
    already in the signature) is ignored instead of raising TypeError.

    Args:
        registered_tool: Tool whose function signature is inspected.
        arguments: Argument dict mutated in place.
    """
    try:
        params = inspect.signature(registered_tool.func).parameters
    except (TypeError, ValueError):
        return
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return
    unknown = [key for key in arguments if key not in params]
    for key in unknown:
        del arguments[key]
    if unknown:
        log.debug(
            "Tool %s ignoring unknown arguments: %s",
            registered_tool.name,
            ",".join(unknown),
        )

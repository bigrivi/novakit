from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from novakit.llm.provider import LLMProvider, ToolCall, ToolResult


@dataclass
class ToolContext:
    """Runtime context injected into tool functions by the agent.

    Tools declare an optional ``turn_context`` parameter to receive this.
    The agent detects the parameter name and injects it automatically;
    tools without it are unaffected. ``tool_call_id`` carries the outer
    model-requested call id so a tool can correlate nested calls; it
    defaults to ``""`` when no call id exists.
    """

    llm: LLMProvider
    model: str
    provider: str
    # The agent's own tool schemas. Tools that make their own model call must
    # forward these so the request is shaped like an agent turn; some gateways
    # reject a tool-less one (see novakit.llm.oneshot).
    tool_schemas: list[dict] | None = None
    # Host-bridge seam: run one nested tool call through the same
    # behavior/approval/guardrail/cancel chain without persisting it to the
    # model session. Nested events stay visible on the parent stream; only
    # the outer tool result enters model context (Code Mode host bridge).
    invoke_nested: Callable[[str, ToolCall, dict], Awaitable[ToolResult]] | None = None
    # Outer model-requested call id, so a tool can correlate nested calls.
    # Trailing field: older positional construction
    # ``ToolContext(llm, model, provider, tool_schemas, ...)`` keeps binding
    # the 4th argument to ``tool_schemas``. Defaults to ``""``.
    tool_call_id: str = ""
    # Owning session id, filled by the runtime when a session is active.
    # Tools that need session-scoped state (e.g. task tools) read it from
    # here instead of declaring a model-visible ``session_id`` parameter.
    # Trailing field with a default, so older construction keeps working.
    session_id: str = ""

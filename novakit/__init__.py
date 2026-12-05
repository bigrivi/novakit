"""Embeddable LLM agent primitives.

Providers, streaming events, tool registration and execution, sessions,
compaction, MCP, background tasks, skills, checkpoints, and deterministic
testing doubles. It intentionally has no user-directory or persistence
defaults.
"""

from novakit.agent import (
    Agent,
    AgentConfig,
    AgentOptions,
    Conversation,
    CoreAgentConfig,
    CoreConfig,
    RunResult,
)
from novakit.events import AgentEvent, AgentEventFrame, EventBus
from novakit.llm import LLMProvider, Message, ToolResult, create_provider
from novakit.session import Message as SessionMessage
from novakit.session import SessionProtocol
from novakit.tools import ToolContext, ToolRegistry, tool
from novakit.version import __version__

__all__ = [
    "Agent",
    "AgentConfig",
    "AgentEvent",
    "AgentEventFrame",
    "AgentOptions",
    "Conversation",
    "CoreAgentConfig",
    "CoreConfig",
    "EventBus",
    "LLMProvider",
    "Message",
    "RunResult",
    "SessionMessage",
    "SessionProtocol",
    "ToolContext",
    "ToolRegistry",
    "ToolResult",
    "__version__",
    "create_provider",
    "tool",
]

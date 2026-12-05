"""Tool registration and generic execution behavior."""

from novakit.tools.approval import (
    ApprovalManager,
    ApprovalRequest,
    InMemoryApprovalManager,
)
from novakit.tools.behavior import (
    ApprovalRequiredBehavior,
    DefaultToolBehavior,
    PreExecutionCheck,
    ToolBehavior,
    TurnContext,
)
from novakit.tools.context import ToolContext
from novakit.tools.registry import (
    Tool,
    ToolDefinitionError,
    ToolRegistry,
    get_registry,
    tool,
)

__all__ = [
    "ApprovalManager",
    "ApprovalRequest",
    "ApprovalRequiredBehavior",
    "DefaultToolBehavior",
    "InMemoryApprovalManager",
    "PreExecutionCheck",
    "Tool",
    "ToolBehavior",
    "ToolContext",
    "ToolDefinitionError",
    "ToolRegistry",
    "TurnContext",
    "get_registry",
    "tool",
]

"""Agent-level errors shared by the runtime core and the turn loop."""

from __future__ import annotations

__all__ = ["MissingProviderError"]


class MissingProviderError(RuntimeError):
    """Raised when a turn needs an LLM provider but none was configured."""

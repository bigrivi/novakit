"""Core agent configuration plus host compatibility superset.

The runtime depends only on :class:`CoreConfig`. :class:`AgentConfig` keeps
the original field order for host compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@runtime_checkable
class CoreConfig(Protocol):
    """Configuration fields read by the shared agent turn loop."""

    model: str
    provider: str
    max_iterations: int
    reasoning_effort: str | None
    temperature: float | None


@dataclass
class CoreAgentConfig:
    """Minimal standalone configuration satisfying :class:`CoreConfig`.

    Use this when no host compatibility fields are needed: ``model`` is
    required, ``provider`` defaults to ``""`` meaning "take it from the
    LLM provider's ``provider_name``" (see :meth:`Agent.effective_provider
    <novakit.agent.core.Agent.effective_provider>`).
    """

    # Model id the turn loop sends to the provider (e.g. "llama3.1").
    model: str
    # Provider key; "" falls back to the LLM provider's own name.
    provider: str = ""
    max_iterations: int = 100
    # Reasoning level for this run. None means "whatever the model config
    # declares", which is also what a provider that has no such concept gets.
    reasoning_effort: str | None = None
    # Sampling temperature for this run. None means "send no temperature":
    # the provider's own default (including any request_options pin) applies.
    temperature: float | None = None


@dataclass
class AgentConfig:
    """Tunable inputs for one agent run.

    Only ``model``, ``provider``, ``max_iterations``, ``reasoning_effort``,
    and ``temperature`` (the :class:`CoreConfig` fields) are read by the
    standalone core; the rest are host compatibility fields the core ignores.

    Field order is frozen in 0.x: do not add new host fields here, and
    removing or reordering fields is a major change.
    """

    # Model key as defined in config.json (e.g., "my-gemma")
    model: str = "gpt-4o"
    provider: str = "ollama"
    max_iterations: int = 100
    # Host compatibility field; the core ignores it.
    max_tokens: int = 8192
    # Sampling temperature for this run, read by the core. None sends no
    # temperature, so the provider default applies; hosts that previously
    # set 0.7 expecting it to be ignored keep that behavior only via None.
    temperature: float | None = None
    # Host compatibility field; the core ignores it.
    tools: list | None = None
    # Host compatibility field; the core ignores it.
    memory_review_interval: int = 10
    # Reasoning level for this run. None means "whatever the model config
    # declares", which is also what a provider that has no such concept gets.
    reasoning_effort: str | None = None
    # Host compatibility field; the core ignores it. Ask a model to review
    # flagged actions instead of interrupting the user for every one.
    shell_review: bool = False
    # Host compatibility field; the core ignores it. ``ask`` waits for a
    # human; ``dontAsk`` refuses instead, for runs with nobody at keyboard.
    permission_mode: str = "ask"
    # Host compatibility field; the core ignores it. When True, the shell
    # tool refuses anything it cannot prove only reads.
    shell_read_only: bool = False


__all__ = ["AgentConfig", "CoreAgentConfig", "CoreConfig"]

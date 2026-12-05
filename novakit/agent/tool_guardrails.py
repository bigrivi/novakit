from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class GuardrailAction(Enum):
    """Decision returned after observing one tool execution."""

    ALLOW = "allow"
    WARN = "warn"
    HALT = "halt"


@dataclass
class GuardrailObservation:
    """One completed tool call retained for loop-pattern checks."""

    tool_name: str
    args_hash: str
    success: bool


@dataclass
class ToolGuardrails:
    """Detect repeated calls, repeated failures and read-only tool loops.

    The default ``read_tools`` set keeps historical host tool names for
    compatibility and is frozen in 0.x; hosts should pass ``read_tools``
    explicitly, for example derived from ``Tool.read_only``.
    """

    max_same_call: int = 5
    max_same_failure: int = 3
    max_no_write_reads: int = 10
    read_tools: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {
                "read",
                "grep",
                "glob",
                "web_search",
                "web_fetch",
                "list_skills",
                "search_memory",
                "list_memories",
                "get_state",
            }
        )
    )

    _calls: deque[GuardrailObservation] = field(default_factory=deque)
    _consecutive_failures: dict[str, int] = field(default_factory=dict)

    _last_write_index: int = 0

    @staticmethod
    def _hash_args(args: dict[str, Any]) -> str:
        raw = json.dumps(args, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def observe(
        self, tool_name: str, args: dict[str, Any], success: bool
    ) -> GuardrailAction:
        """Record one tool result and return the loop decision it triggers.

        Args:
            tool_name: Registry name of the executed tool.
            args: Arguments the tool actually received.
            success: Whether the tool completed successfully.

        Returns:
            Whether to allow, warn about, or halt the current tool loop.
        """
        args_hash = self._hash_args(args)
        obs = GuardrailObservation(
            tool_name=tool_name,
            args_hash=args_hash,
            success=success,
        )
        self._calls.append(obs)

        if tool_name not in self.read_tools:
            self._last_write_index = len(self._calls)

        consecutive_same = 0
        skipped_current = False
        for prev in reversed(self._calls):
            if not skipped_current:
                skipped_current = True
                continue
            if prev.tool_name == tool_name and prev.args_hash == args_hash:
                consecutive_same += 1
            else:
                break

        decision = GuardrailAction.ALLOW
        if consecutive_same >= self.max_same_call:
            decision = GuardrailAction.HALT
        elif not success:
            key = f"{tool_name}:{args_hash}"
            self._consecutive_failures[key] = self._consecutive_failures.get(key, 0) + 1
            if self._consecutive_failures[key] >= self.max_same_failure:
                decision = GuardrailAction.HALT
        else:
            key = f"{tool_name}:{args_hash}"
            self._consecutive_failures.pop(key, None)

        if decision is GuardrailAction.ALLOW and tool_name in self.read_tools:
            recent_no_write = len(self._calls) - self._last_write_index
            if recent_no_write > self.max_no_write_reads:
                decision = GuardrailAction.WARN

        self._trim_window()
        return decision

    def _trim_window(self) -> None:
        """Drop observations older than any loop decision can still read."""
        window = max(self.max_same_call + 1, self.max_no_write_reads + 1, 2)
        while len(self._calls) > window:
            self._calls.popleft()
            self._last_write_index = max(0, self._last_write_index - 1)

    def reset(self) -> None:
        """Clear all observations and loop counters for a new request."""
        self._calls.clear()
        self._consecutive_failures.clear()
        self._last_write_index = 0

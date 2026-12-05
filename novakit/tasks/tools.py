"""Model-facing tools over a BackgroundTaskManager (explicit opt-in).

The host builds a :class:`BackgroundTaskManager`, registers its own
executors, and calls :func:`make_task_tools` to get ``task_submit`` /
``task_get`` / ``task_wait`` / ``task_cancel`` tool functions. Nothing
registers automatically: the host registers the returned functions on its
own :class:`ToolRegistry`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable

from novakit.llm.provider import ToolResult
from novakit.tasks.manager import BackgroundTaskManager, TaskLimitError
from novakit.tasks.models import TaskRecord
from novakit.tools.context import ToolContext
from novakit.tools.registry import tool

log = logging.getLogger(__name__)

#: Wait applied by ``task_wait`` when the model passes no timeout.
DEFAULT_TOOL_WAIT_SECONDS = 5.0

_NO_SESSION_CONTENT = "No session context available; task tools need an active session."

_TRIMMED_FIELDS = (
    "task_id",
    "kind",
    "status",
    "result",
    "error",
    "progress",
    "label",
)


def _serialize_record(record: TaskRecord) -> str:
    """Render a task as trimmed JSON (stable tool-facing shape).

    Only ``task_id``, ``kind``, ``status``, ``result``, ``error``,
    ``progress``, and ``label`` are included; the bounded output tail,
    timestamps, and session ownership stay out of model context.
    """
    payload = {field: getattr(record, field) for field in _TRIMMED_FIELDS}
    return json.dumps(payload, ensure_ascii=False, default=str)


def _session_of(turn_context: ToolContext | None) -> str:
    """Return the owning session id, or "" when no session is active."""
    if turn_context is None:
        return ""
    return turn_context.session_id or ""


def make_task_tools(manager: BackgroundTaskManager) -> list[Callable]:
    """Build task tools over *manager* for model-driven background work.

    Args:
        manager: Task manager with the host's executors already registered.

    Returns:
        Four ``@tool``-decorated async functions — ``task_submit``,
        ``task_get``, ``task_wait``, ``task_cancel`` — ready for
        ``ToolRegistry.register``. ``session_id`` never appears in a tool
        schema: it is taken from the injected ``turn_context`` only, so all
        four fail with "No session context available" outside a live turn.

    These tools only submit, poll, and cancel host-registered task kinds.
    They provide no shell or code execution themselves; a model that wants
    to run code still needs a host executor (and host approval policy)
    registered for that kind.
    """

    @tool()
    async def task_submit(
        kind: str,
        arguments: dict,
        label: str = "",
        timeout_seconds: float | None = None,
        turn_context: ToolContext | None = None,
    ) -> ToolResult:
        """Submit background work of a host-registered kind.

        Args:
            kind: Registered executor kind to run.
            arguments: Executor-specific arguments object.
            label: Short user-facing description (defaults to *kind*).
            timeout_seconds: Executor runtime limit, or null for unbounded.

        Returns:
            The new task id plus its initial trimmed record JSON.
        """
        session_id = _session_of(turn_context)
        if not session_id:
            return ToolResult(
                success=False, content=_NO_SESSION_CONTENT, error="no-session"
            )
        try:
            record = manager.submit(
                kind,
                dict(arguments),
                session_id=session_id,
                label=label or kind,
                timeout_seconds=(
                    None if timeout_seconds is None else max(1, int(timeout_seconds))
                ),
                background=True,
            )
        except KeyError:
            return ToolResult(
                success=False,
                content=f"Unknown task kind {kind!r}.",
                error=f"Unknown task kind {kind!r}",
            )
        except TaskLimitError as error:
            return ToolResult(success=False, content=str(error), error=str(error))
        return ToolResult(
            content=f"Submitted task {record.task_id} (kind={record.kind}).\n"
            f"{_serialize_record(record)}"
        )

    @tool()
    async def task_get(
        task_id: str, turn_context: ToolContext | None = None
    ) -> ToolResult:
        """Read one owned task's trimmed record.

        Args:
            task_id: Task identifier from ``task_submit``.

        Returns:
            Trimmed record JSON, or a failure when the task is unknown or
            owned by another session.
        """
        session_id = _session_of(turn_context)
        if not session_id:
            return ToolResult(
                success=False, content=_NO_SESSION_CONTENT, error="no-session"
            )
        record = manager.get(task_id, session_id)
        if record is None:
            return ToolResult(
                success=False,
                content=f"Unknown task {task_id!r} for this session.",
                error=f"Unknown task {task_id!r}",
            )
        return ToolResult(content=_serialize_record(record))

    @tool()
    async def task_wait(
        task_id: str,
        timeout: float | None = None,
        turn_context: ToolContext | None = None,
    ) -> ToolResult:
        """Wait briefly for a task, then report its current record.

        Args:
            task_id: Task identifier from ``task_submit``.
            timeout: Seconds to wait (defaults to 5 when omitted).

        Returns:
            Trimmed record JSON on completion; when the wait expires first,
            a still-running note plus the current record.
        """
        session_id = _session_of(turn_context)
        if not session_id:
            return ToolResult(
                success=False, content=_NO_SESSION_CONTENT, error="no-session"
            )
        if manager.get(task_id, session_id) is None:
            return ToolResult(
                success=False,
                content=f"Unknown task {task_id!r} for this session.",
                error=f"Unknown task {task_id!r}",
            )
        record = await manager.wait(
            task_id,
            session_id,
            timeout=DEFAULT_TOOL_WAIT_SECONDS if timeout is None else timeout,
        )
        if record is None:
            current = manager.get(task_id, session_id)
            status = current.status if current is not None else "unknown"
            body = _serialize_record(current) if current is not None else "{}"
            return ToolResult(content=f"Task {task_id} is still {status}.\n{body}")
        return ToolResult(content=_serialize_record(record))

    @tool()
    async def task_cancel(
        task_id: str, turn_context: ToolContext | None = None
    ) -> ToolResult:
        """Cancel an active owned task.

        Args:
            task_id: Task identifier from ``task_submit``.

        Returns:
            Whether an active owned task was cancelled.
        """
        session_id = _session_of(turn_context)
        if not session_id:
            return ToolResult(
                success=False, content=_NO_SESSION_CONTENT, error="no-session"
            )
        cancelled = await manager.cancel(task_id, session_id)
        if cancelled:
            return ToolResult(content=f"Cancelled task {task_id}.")
        return ToolResult(
            content=f"Task {task_id} was not active (finished, unknown, or owned elsewhere)."
        )

    return [task_submit, task_get, task_wait, task_cancel]


__all__ = ["DEFAULT_TOOL_WAIT_SECONDS", "make_task_tools"]

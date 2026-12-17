"""Execution of one background task with bounded lifetime and output."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Callable, Mapping

from novakit.tasks.models import (
    TERMINAL_STATUSES,
    TaskExecutor,
    TaskRecord,
    TaskStatus,
)

log = logging.getLogger(__name__)


@contextlib.asynccontextmanager
async def _maybe(semaphore: asyncio.Semaphore, skip: bool) -> AsyncIterator[None]:
    """Acquire ``semaphore`` unless ``skip``; a no-op gate for unlimited kinds."""
    if skip:
        yield
        return
    async with semaphore:
        yield


class ExecutionContext:
    """Bounded output and progress reporting for one running task."""

    def __init__(self, record: TaskRecord, max_output_chars: int) -> None:
        """Bind the record and output bound.

        Args:
            record: Task record mutated in place.
            max_output_chars: Maximum retained output characters.
        """
        self._record = record
        self._max_output_chars = max_output_chars

    def write_output(self, text: str) -> None:
        """Append output to the task's bounded tail."""
        if not text:
            return
        self._record.output_bytes += len(text.encode("utf-8", errors="replace"))
        combined = self._record.output_tail + text
        if len(combined) > self._max_output_chars:
            self._record.output_tail = combined[-self._max_output_chars :]
            self._record.output_truncated = True
        else:
            self._record.output_tail = combined
        self._record.last_activity_at_ms = int(time.time() * 1000)

    def update_progress(
        self, progress: float | None, message: str | None = None
    ) -> None:
        """Update optional progress and its human-readable message."""
        if progress is not None:
            progress = max(0.0, min(1.0, progress))
        self._record.progress = progress
        self._record.progress_message = message
        self._record.last_activity_at_ms = int(time.time() * 1000)

    def set_metadata(self, key: str, value: object) -> None:
        """Attach an executor-specific value to the task snapshot."""
        self._record.metadata[key] = value


class TaskRunner:
    """Run one task record through its executor to a terminal state."""

    def __init__(
        self,
        record: TaskRecord,
        executor: TaskExecutor,
        arguments: Mapping[str, object],
        pool: asyncio.Semaphore,
        *,
        unlimited: bool,
        max_output_chars: int,
        notify: Callable[[TaskRecord], None],
        finish: Callable[[TaskRecord, TaskStatus], None],
    ) -> None:
        """Bind the task record, executor, pool, and manager callbacks.

        Args:
            record: Task record mutated in place.
            executor: Registered executor running the work.
            arguments: Executor-specific arguments.
            pool: Semaphore acquired for this task's whole run.
            unlimited: Skip the pool for unlimited kinds.
            max_output_chars: Maximum retained output/result characters.
            notify: Manager callback for state transitions.
            finish: Manager callback settling a terminal status.
        """
        self._record = record
        self._executor = executor
        self._arguments = arguments
        self._pool = pool
        self._unlimited = unlimited
        self._max_output_chars = max_output_chars
        self._notify = notify
        self._finish = finish

    async def run(self) -> None:
        """Run the executor under the task's dynamic timeout and pool."""
        record = self._record
        # Unlimited kinds skip whichever pool they were given, so a nested
        # delegation can never deadlock waiting on a slot a parent already
        # holds. The pool itself was picked at submit time and is held for the
        # whole run via `async with`, so a task that detaches later still
        # releases exactly the slot it took.
        try:
            async with _maybe(self._pool, self._unlimited):
                if record.status != "queued":
                    return
                record.status = "running"
                record.started_at_ms = int(time.time() * 1000)
                record.last_activity_at_ms = record.started_at_ms
                self._notify(record)
                context = ExecutionContext(record, self._max_output_chars)
                # The limit is re-read on every pass rather than handed to
                # asyncio.wait_for, because wait_for fixes its deadline at the
                # call: mark_background lifting the limit afterwards would not
                # be noticed and the task would still be killed on the original
                # deadline.
                execution = asyncio.create_task(
                    self._executor.execute(self._arguments, context),
                    name=f"task_run_{record.task_id}",
                )
                started = time.monotonic()
                try:
                    while True:
                        limit = record.timeout_seconds
                        if limit is None:
                            result = await execution
                            break
                        remaining = limit - (time.monotonic() - started)
                        if remaining <= 0:
                            raise TimeoutError
                        done, _pending = await asyncio.wait(
                            {execution}, timeout=remaining
                        )
                        if done:
                            result = execution.result()
                            break
                        # Out of time as far as this wait is concerned;
                        # loop to re-read the limit, which may have been lifted.
                except TimeoutError:
                    record.error = (
                        f"Task exceeded its {record.timeout_seconds}s runtime limit"
                    )
                    self._finish(record, "timed_out")
                    return
                finally:
                    # Cancellation arrives here too, and the executor is what
                    # knows how to tear down a child process, so it has to be
                    # cancelled and given the chance to run its cleanup.
                    if not execution.done():
                        execution.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await execution
                record.result = result.result
                if len(record.result) > self._max_output_chars:
                    record.result = record.result[-self._max_output_chars :]
                    record.output_truncated = True
                record.exit_code = result.exit_code
                record.error = result.error
                self._finish(record, "succeeded" if result.success else "failed")
        except asyncio.CancelledError:
            if record.status not in TERMINAL_STATUSES:
                self._finish(record, "cancelled")
            raise
        except Exception as error:
            log.exception("Background task %s failed", record.task_id)
            record.error = str(error)
            self._finish(record, "failed")

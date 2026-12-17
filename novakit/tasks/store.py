"""Task record storage, retention eviction, and snapshot queries."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace

from novakit.tasks.models import TERMINAL_STATUSES, TaskRecord


def snapshot(record: TaskRecord) -> TaskRecord:
    """Return a shallow copy safe to expose to callers."""
    return replace(record)


class TaskStore:
    """Own task records, completion events, and retention bounds."""

    def __init__(self, retention_seconds: int, max_retained_tasks: int) -> None:
        """Configure retention bounds.

        Args:
            retention_seconds: How long terminal records remain queryable.
            max_retained_tasks: Hard cap on retained task records.
        """
        self._retention_ms = max(1, retention_seconds) * 1000
        self._max_retained_tasks = max(1, max_retained_tasks)
        self.records: dict[str, TaskRecord] = {}
        self.completion_events: dict[str, asyncio.Event] = {}

    def add(self, record: TaskRecord) -> None:
        """Store a newly submitted record."""
        self.records[record.task_id] = record

    def open_completion_event(self, task_id: str) -> None:
        """Create the event ``wait`` blocks on until completion."""
        self.completion_events[task_id] = asyncio.Event()

    def remove(self, task_id: str) -> None:
        """Drop a record and its completion event."""
        self.records.pop(task_id, None)
        self.completion_events.pop(task_id, None)

    def owned(self, task_id: str, session_id: str) -> TaskRecord | None:
        """Return the record only when it belongs to ``session_id``."""
        record = self.records.get(task_id)
        if record is None or record.session_id != session_id:
            return None
        return record

    def get(self, task_id: str, session_id: str) -> TaskRecord | None:
        """Return an owned snapshot after retention cleanup."""
        self.evict_stale()
        record = self.owned(task_id, session_id)
        return snapshot(record) if record is not None else None

    def list_all(self) -> list[TaskRecord]:
        """Every retained snapshot, oldest first, after retention cleanup."""
        self.evict_stale()
        return [
            snapshot(record)
            for record in sorted(
                self.records.values(), key=lambda item: item.created_at_ms
            )
        ]

    def list_for_session(self, session_id: str) -> list[TaskRecord]:
        """Retained background snapshots owned by a session, newest first."""
        self.evict_stale()
        records = [
            snapshot(record)
            for record in self.records.values()
            if record.session_id == session_id and record.background
        ]
        return sorted(records, key=lambda item: item.created_at_ms, reverse=True)

    def evict_stale(self) -> None:
        """Drop expired terminal records and enforce the retained-task cap."""
        now_ms = int(time.time() * 1000)
        stale_ids = [
            task_id
            for task_id, record in self.records.items()
            if record.finished_at_ms is not None
            and now_ms - record.finished_at_ms > self._retention_ms
        ]
        for task_id in stale_ids:
            self.remove(task_id)

        if len(self.records) <= self._max_retained_tasks:
            return
        finished_records = sorted(
            (
                record
                for record in self.records.values()
                if record.status in TERMINAL_STATUSES
            ),
            key=lambda record: record.finished_at_ms or 0,
        )
        remove_count = len(self.records) - self._max_retained_tasks
        for record in finished_records[:remove_count]:
            self.remove(record.task_id)
